"""
vision_pipeline/dynamic_search.py — Dynamic Radius Tile Search.

Implements an expanding concentric search to locate the best-matching map tile
for a given query frame. Search expands from the last-known tile outward until
a confident match is found or MAX_SEARCH_RADIUS is reached.

CRITICAL SAFEGUARD:
    If the system has been matching the same tile for >50 consecutive frames,
    it could indicate a homography/tile loop (e.g., featureless region,
    degenerate H, or MAVLink attitude cancellation). A DEBUG warning is emitted
    and the search is forced to sample boundary tiles.
"""

import logging
import threading
from typing import Callable, List, Optional, Tuple

import numpy as np

from map_database.pkl_store import PklTileStore
from map_database.tile_math import lat_lon_to_tile, neighbour_tiles

logger = logging.getLogger(__name__)

# Type alias: match function signature
#   match_fn(query_img, tile_img) -> confidence [0.0 – 1.0]
MatchFn = Callable[[np.ndarray, np.ndarray], float]


class DynamicSearch:
    """
    Manages tile candidate generation and best-match selection.

    The search state (current tile, same-tile streak) is maintained across
    frames to support the loop-detection safeguard.

    Args:
        store:                PKL tile store instance.
        zoom:                 Zoom level.
        initial_search_grid:  Starting radius (tiles).
        max_search_radius:    Maximum expansion radius (tiles).
        confidence_threshold: Minimum inlier ratio to accept a match.
        loop_frame_limit:     Frames on same tile before forcing boundary check.
    """

    def __init__(
        self,
        store: PklTileStore,
        zoom: int,
        initial_search_grid: int = 2,
        max_search_radius: int = 8,
        confidence_threshold: float = 0.7,
        loop_frame_limit: int = 50,
    ) -> None:
        self._store = store
        self._zoom = zoom
        self._initial_radius = initial_search_grid
        self._max_radius = max_search_radius
        self._threshold = confidence_threshold
        self._loop_limit = loop_frame_limit

        self._lock = threading.Lock()

        # State across frames
        self._current_tile: Optional[Tuple[int, int]] = None
        self._same_tile_count: int = 0
        self._last_confidence: float = 0.0
        self._total_searches: int = 0

    # ------------------------------------------------------------------
    # Seed from GPS / initial position
    # ------------------------------------------------------------------

    def seed(self, lat: float, lon: float) -> None:
        """
        Seed the starting tile from a known lat/lon (e.g., from startup GPS fix).

        Args:
            lat: Latitude in decimal degrees.
            lon: Longitude in decimal degrees.
        """
        tx, ty = lat_lon_to_tile(lat, lon, self._zoom)
        with self._lock:
            self._current_tile = (tx, ty)
            self._same_tile_count = 0
        logger.info(
            "DynamicSearch seeded: tile (%d, %d) from lat=%.6f lon=%.6f",
            tx, ty, lat, lon,
        )

    # ------------------------------------------------------------------
    # Main search
    # ------------------------------------------------------------------

    def search(
        self,
        query_img: np.ndarray,
        match_fn: MatchFn,
    ) -> Optional[Tuple[int, int, float]]:
        """
        Search for the best-matching tile around the current position estimate.

        Expands outward from ``_current_tile`` radius by radius until a tile
        exceeds the confidence threshold, or returns the best-seen candidate.

        Args:
            query_img: Preprocessed BGR query frame (camera image).
            match_fn:  Function(query_img, tile_img) → confidence float.

        Returns:
            (tile_x, tile_y, confidence) of best match, or None if no tile
            could be found at any radius.
        """
        with self._lock:
            current = self._current_tile
            same_count = self._same_tile_count
            self._total_searches += 1

        # ---- Loop-detection safeguard ----
        if current is not None and same_count >= self._loop_limit:
            logger.debug(
                "Potential homography loop detected — forcing boundary check "
                "(same tile (%d,%d) for %d consecutive frames).",
                current[0], current[1], same_count,
            )
            # Force search at max radius to escape the stuck tile
            best = self._search_at_radius(
                query_img, match_fn, current, self._max_radius, force=True
            )
        else:
            best = self._expanding_search(query_img, match_fn, current)

        if best is None:
            logger.debug("DynamicSearch: no matching tile found in radius %d.", self._max_radius)
            return None

        best_tx, best_ty, best_conf = best

        # ---- Update state ----
        with self._lock:
            if self._current_tile == (best_tx, best_ty):
                self._same_tile_count += 1
            else:
                logger.debug(
                    "Tile boundary crossed: (%s) → (%d, %d) conf=%.3f",
                    str(self._current_tile), best_tx, best_ty, best_conf,
                )
                self._same_tile_count = 0
            self._current_tile = (best_tx, best_ty)
            self._last_confidence = best_conf

        return best_tx, best_ty, best_conf

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _expanding_search(
        self,
        query_img: np.ndarray,
        match_fn: MatchFn,
        center: Optional[Tuple[int, int]],
    ) -> Optional[Tuple[int, int, float]]:
        """
        Expand search from ``center`` outward up to ``_max_radius``.

        Returns the first tile that exceeds the threshold, or the globally
        best-seen tile after exhausting all radii.
        """
        if center is None:
            # No position estimate — search entire loaded store (expensive)
            logger.warning(
                "DynamicSearch: no current tile — scanning all %d tiles.",
                len(self._store),
            )
            return self._scan_all(query_img, match_fn)

        best_tile: Optional[Tuple[int, int, float]] = None

        for radius in range(0, self._max_radius + 1):
            result = self._search_at_radius(query_img, match_fn, center, radius)
            if result is not None:
                if result[2] >= self._threshold:
                    return result  # Good enough — stop expanding
                if best_tile is None or result[2] > best_tile[2]:
                    best_tile = result

        return best_tile

    def _search_at_radius(
        self,
        query_img: np.ndarray,
        match_fn: MatchFn,
        center: Tuple[int, int],
        radius: int,
        force: bool = False,
    ) -> Optional[Tuple[int, int, float]]:
        """
        Evaluate all tiles at exactly ``radius`` distance from ``center``.

        When radius=0, only the center tile is checked.
        When force=True, all tiles at this radius are always checked.

        Returns:
            (tile_x, tile_y, confidence) of best candidate, or None.
        """
        cx, cy = center
        if radius == 0:
            candidates: List[Tuple[int, int]] = [(cx, cy)]
        else:
            neighbours = neighbour_tiles(cx, cy, self._zoom, radius)
            # Keep only the ring at exactly this radius (Manhattan distance)
            candidates = [
                (tx, ty) for tx, ty in neighbours
                if max(abs(tx - cx), abs(ty - cy)) == radius
            ]

        best: Optional[Tuple[int, int, float]] = None
        for tx, ty in candidates:
            tile_img = self._store.get_tile(self._zoom, tx, ty)
            if tile_img is None:
                continue
            conf = match_fn(query_img, tile_img)
            if best is None or conf > best[2]:
                best = (tx, ty, conf)
                if conf >= self._threshold and not force:
                    # Short-circuit within this radius
                    return best

        return best

    def _scan_all(
        self,
        query_img: np.ndarray,
        match_fn: MatchFn,
    ) -> Optional[Tuple[int, int, float]]:
        """Brute-force scan all tiles (used only when position is unknown)."""
        best: Optional[Tuple[int, int, float]] = None
        for key in self._store.all_keys():
            _, tx, ty = key
            tile_img = self._store.get_tile(self._zoom, tx, ty)
            if tile_img is None:
                continue
            conf = match_fn(query_img, tile_img)
            if best is None or conf > best[2]:
                best = (tx, ty, conf)
        return best

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def current_tile(self) -> Optional[Tuple[int, int]]:
        """Current best-estimate tile (x, y)."""
        with self._lock:
            return self._current_tile

    @property
    def same_tile_count(self) -> int:
        """Number of consecutive frames matched to the current tile."""
        with self._lock:
            return self._same_tile_count

    @property
    def last_confidence(self) -> float:
        """Confidence score from the most recent successful search."""
        with self._lock:
            return self._last_confidence
