"""
vision_pipeline/composite_matcher.py — Multi-Strategy Composite Tile Matcher.

Replaces the single-tile AKAZE matcher with a robust hybrid approach:

1. Builds a 3×3 tile composite around the search center for each candidate
2. Runs ORB feature matching on CLAHE-equalized imagery (structural)
3. Falls back to template correlation on Canny edge maps
4. Optionally uses terrain classification for cross-season matching

Scale-aware: resizes the drone query to match tile GSD based on
altitude and camera FOV.

At 100-120m altitude with 75° FOV, the drone frame covers ~184m,
which is ~1.2 tiles at zoom 18. This means nearly 1:1 scale matching
when resizing the drone frame to 256px width.
"""

import logging
import math
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from map_database.pkl_store import PklTileStore
from map_database.tile_math import (
    tile_bounds_lat_lon,
    pixel_to_lat_lon,
    tile_ground_resolution_m,
    TILE_SIZE,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# ORB + BFMatcher singletons
# ---------------------------------------------------------------------------

_orb = cv2.ORB_create(
    nfeatures=3000,
    scaleFactor=1.2,
    nlevels=12,
    edgeThreshold=12,
    patchSize=31,
    fastThreshold=8,
)

_bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

_flann_index_params = dict(algorithm=6, table_number=6, key_size=12, multi_probe_level=1)
_flann_search_params = dict(checks=64)
_flann = cv2.FlannBasedMatcher(_flann_index_params, _flann_search_params)

_clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))


# ---------------------------------------------------------------------------
# Scale-Aware Query Preparation
# ---------------------------------------------------------------------------

def compute_query_scale(
    altitude_m: float,
    camera_fov_deg: float,
    frame_width_px: int,
    frame_height_px: int,
    lat: float,
    zoom: int,
) -> Tuple[int, int]:
    """
    Compute the pixel dimensions to resize the drone query image
    so that it matches the tile's ground sampling distance (GSD).

    At 120m altitude, 75° FOV → drone covers ~184m ground width.
    At zoom 18 (~0.586 m/px) → 184m = 314px on tile.
    So resize drone frame from 960px → 314px for 1:1 GSD matching.

    Args:
        altitude_m: Drone altitude in metres AGL.
        camera_fov_deg: Horizontal field of view in degrees.
        frame_width_px: Original frame width in pixels.
        frame_height_px: Original frame height in pixels.
        lat: Current latitude (for GSD computation).
        zoom: Tile zoom level.

    Returns:
        (target_width, target_height) in pixels at tile GSD.
    """
    # Ground width covered by camera
    half_fov_rad = math.radians(camera_fov_deg / 2.0)
    ground_width_m = 2.0 * altitude_m * math.tan(half_fov_rad)
    ground_height_m = ground_width_m * frame_height_px / frame_width_px

    # Tile ground resolution
    gsd = tile_ground_resolution_m(lat, zoom)  # metres per pixel

    # Target dimensions at tile scale
    target_w = max(32, int(ground_width_m / gsd))
    target_h = max(24, int(ground_height_m / gsd))

    return target_w, target_h


# ---------------------------------------------------------------------------
# Composite Builder
# ---------------------------------------------------------------------------

def build_composite(
    store: PklTileStore,
    center_tx: int,
    center_ty: int,
    zoom: int,
    radius: int = 1,
) -> Tuple[Optional[np.ndarray], int, int]:
    """
    Build a (2*radius+1) × (2*radius+1) tile composite centered on (center_tx, center_ty).

    Args:
        store: Tile store.
        center_tx, center_ty: Center tile coordinates.
        zoom: Zoom level.
        radius: Number of tiles around center (1 = 3×3, 2 = 5×5).

    Returns:
        (composite_bgr, offset_x, offset_y) where offsets are the pixel
        position of the center tile's top-left corner within the composite.
        Returns (None, 0, 0) if no tiles available.
    """
    size = 2 * radius + 1
    composite = np.zeros((size * TILE_SIZE, size * TILE_SIZE, 3), dtype=np.uint8)
    has_any = False

    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            tile = store.get_tile(zoom, center_tx + dx, center_ty + dy)
            if tile is not None:
                py = (dy + radius) * TILE_SIZE
                px = (dx + radius) * TILE_SIZE
                # Handle different tile formats
                if len(tile.shape) == 2:
                    tile = cv2.cvtColor(tile, cv2.COLOR_GRAY2BGR)
                elif tile.shape[2] == 4:
                    tile = cv2.cvtColor(tile, cv2.COLOR_BGRA2BGR)
                h, w = tile.shape[:2]
                composite[py:py + h, px:px + w] = tile
                has_any = True

    if not has_any:
        return None, 0, 0

    offset_x = radius * TILE_SIZE
    offset_y = radius * TILE_SIZE
    return composite, offset_x, offset_y


# ---------------------------------------------------------------------------
# ORB Composite Matcher
# ---------------------------------------------------------------------------

def match_orb_composite(
    query_bgr: np.ndarray,
    composite_gray: np.ndarray,
    lowe_ratio: float = 0.80,
    ransac_reproj: float = 5.0,
) -> Tuple[Optional[np.ndarray], float, List[cv2.DMatch], List[cv2.KeyPoint], List[cv2.KeyPoint]]:
    """
    Match a query image against a tile composite using ORB + CLAHE.

    Args:
        query_bgr: Query image (BGR).
        composite_gray: CLAHE-equalized grayscale composite.
        lowe_ratio: Lowe's ratio test threshold.
        ransac_reproj: RANSAC reprojection error in pixels.

    Returns:
        (H, confidence, good_matches, kp_query, kp_composite)
        H is the 3×3 homography from query → composite.
        confidence is the RANSAC inlier ratio.
    """
    # Prepare query
    if len(query_bgr.shape) == 3:
        gray_q = cv2.cvtColor(query_bgr, cv2.COLOR_BGR2GRAY)
    else:
        gray_q = query_bgr
    gray_q = _clahe.apply(gray_q)

    # Extract ORB features
    kp_q, desc_q = _orb.detectAndCompute(gray_q, None)
    kp_c, desc_c = _orb.detectAndCompute(composite_gray, None)

    if desc_q is None or desc_c is None or len(kp_q) < 4 or len(kp_c) < 4:
        return None, 0.0, [], kp_q or [], kp_c or []

    # kNN matching with Lowe's ratio (FLANN for ORB descriptors)
    try:
        raw_matches = _flann.knnMatch(desc_q, desc_c, k=2)
    except cv2.error:
        try:
            raw_matches = _bf.knnMatch(desc_q, desc_c, k=2)
        except cv2.error:
            return None, 0.0, [], kp_q, kp_c

    good: List[cv2.DMatch] = []
    for pair in raw_matches:
        if len(pair) == 2 and pair[0].distance < lowe_ratio * pair[1].distance:
            good.append(pair[0])

    if len(good) < 4:
        return None, 0.0, good, kp_q, kp_c

    # RANSAC homography
    pts_q = np.float32([kp_q[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    pts_c = np.float32([kp_c[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

    try:
        H, mask = cv2.findHomography(pts_q, pts_c, cv2.RANSAC, ransac_reproj, maxIters=2000, confidence=0.995)
    except cv2.error:
        return None, 0.0, good, kp_q, kp_c

    if H is None or mask is None:
        return None, 0.0, good, kp_q, kp_c

    inliers = int(mask.sum())
    confidence = inliers / len(good)

    # Filter to only inlier matches for visualization
    inlier_matches = [good[i] for i in range(len(good)) if mask[i]]

    return H, confidence, inlier_matches, kp_q, kp_c


# ---------------------------------------------------------------------------
# Template Correlation Matcher (Edge-based, season-invariant)
# ---------------------------------------------------------------------------

def match_template_edges(
    query_bgr: np.ndarray,
    composite_gray: np.ndarray,
    canny_low: int = 40,
    canny_high: int = 120,
) -> Tuple[float, Tuple[int, int]]:
    """
    Match using normalized cross-correlation on Canny edge maps.

    This is highly robust to seasonal/color changes because it only
    looks at structural edges (roads, field boundaries, buildings).

    Args:
        query_bgr: Query image (BGR), already at tile GSD scale.
        composite_gray: Grayscale composite.
        canny_low, canny_high: Canny thresholds.

    Returns:
        (best_score, (match_x, match_y)) — position on the composite.
    """
    if len(query_bgr.shape) == 3:
        gray_q = cv2.cvtColor(query_bgr, cv2.COLOR_BGR2GRAY)
    else:
        gray_q = query_bgr

    # Enhance edges
    edges_q = cv2.Canny(_clahe.apply(gray_q), canny_low, canny_high)
    edges_c = cv2.Canny(_clahe.apply(composite_gray), canny_low, canny_high)

    # Template matching — normalized cross-correlation
    if edges_q.shape[0] >= edges_c.shape[0] or edges_q.shape[1] >= edges_c.shape[1]:
        return 0.0, (0, 0)

    result = cv2.matchTemplate(edges_c, edges_q, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(result)

    return float(max_val), max_loc


# ---------------------------------------------------------------------------
# Terrain Classification Matcher
# ---------------------------------------------------------------------------

# HSV-based terrain classification thresholds
TERRAIN_RULES = [
    # (class_id, name, H_lo, H_hi, S_lo, S_hi, V_lo, V_hi)
    (1, "road",       0,   180,  0,   40,   80,  200),   # Gray/asphalt
    (2, "building",   0,   30,   30,  150,  60,  200),   # Brown/tan
    (3, "vegetation", 30,  85,   40,  255,  30,  255),   # Green
    (4, "water",      90,  135,  40,  255,  20,  200),   # Blue
    (5, "bare_soil",  10,  35,   20,  150,  80,  220),   # Sandy/brown
]


def classify_terrain(bgr_image: np.ndarray) -> np.ndarray:
    """
    Classify each pixel of a BGR image into terrain categories.

    Returns:
        uint8 array of same H×W with class IDs (0=unknown, 1-5=terrain types).
    """
    hsv = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2HSV)
    result = np.zeros(hsv.shape[:2], dtype=np.uint8)

    for class_id, name, h_lo, h_hi, s_lo, s_hi, v_lo, v_hi in TERRAIN_RULES:
        mask = cv2.inRange(hsv, (h_lo, s_lo, v_lo), (h_hi, s_hi, v_hi))
        # Only assign if not already classified (priority: first match wins)
        result[np.logical_and(mask > 0, result == 0)] = class_id

    return result


def terrain_histogram(classification: np.ndarray, n_classes: int = 6) -> np.ndarray:
    """Compute normalized histogram of terrain classes."""
    hist = np.zeros(n_classes, dtype=np.float32)
    total = classification.size
    for c in range(n_classes):
        hist[c] = np.sum(classification == c) / total
    return hist


def match_terrain_histograms(
    query_hist: np.ndarray,
    candidate_hist: np.ndarray,
) -> float:
    """Compare two terrain histograms using histogram intersection (0-1)."""
    return float(np.sum(np.minimum(query_hist, candidate_hist)))


# ---------------------------------------------------------------------------
# Unified Composite Match Engine
# ---------------------------------------------------------------------------

class CompositeMatcher:
    """
    Unified matcher that tries multiple strategies and returns the
    best position estimate with a confidence score.

    Args:
        store: PklTileStore instance.
        zoom: Zoom level.
        altitude_m: Flight altitude in metres.
        camera_fov_deg: Camera horizontal FOV.
        camera_w: Camera frame width in pixels.
        camera_h: Camera frame height in pixels.
        confidence_threshold: Minimum confidence to accept a match.
        composite_radius: Tile radius for composite (1=3×3, 2=5×5).
    """

    def __init__(
        self,
        store: PklTileStore,
        zoom: int,
        camera_fov_deg: float = 75.0,
        camera_w: int = 960,
        camera_h: int = 720,
        confidence_threshold: float = 0.35,
        composite_radius: int = 1,
        lat_hint: float = 23.724,
    ) -> None:
        self._store = store
        self._zoom = zoom
        self._fov = camera_fov_deg
        self._cam_w = camera_w
        self._cam_h = camera_h
        self._threshold = confidence_threshold
        self._comp_radius = composite_radius
        self._lat_hint = lat_hint

        logger.info(
            "CompositeMatcher initialized: FOV=%.0f°, threshold=%.2f",
            camera_fov_deg, confidence_threshold,
        )

    def match_at_tile(
        self,
        query_bgr: np.ndarray,
        center_tx: int,
        center_ty: int,
        altitude_m: float = 50.0,
        heading_deg: float = 0.0,
        **kwargs,
    ) -> Tuple[Optional[Tuple[float, float]], float, Dict]:
        """
        Try to match a drone frame against the tile composite centered
        at (center_tx, center_ty).

        Returns:
            (position, confidence, debug_info)
            position: (lat, lon) or None if no match.
            confidence: 0.0 to 1.0
            debug_info: Dict with match details for visualization.
        """
        # Pre-rotate query image by reverse heading to align it North-up (0 deg)
        h = float(heading_deg) % 360.0
        if h != 0.0:
            center = (self._cam_w / 2.0, self._cam_h / 2.0)
            rot_mat = cv2.getRotationMatrix2D(center, -h, 1.0)
            query_bgr = cv2.warpAffine(
                query_bgr, rot_mat, (self._cam_w, self._cam_h),
                flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=128
            )
        debug = {
            "strategy": "none",
            "H": None,
            "good_matches": [],
            "kp_q": [],
            "kp_t": [],
            "center_tx": center_tx,
            "center_ty": center_ty,
            "composite_offset_x": 0,
            "composite_offset_y": 0,
            "rot_deg": 0.0,
        }

        # Build a larger composite (5x5 tiles) for better NCC search coverage
        comp_radius = max(self._comp_radius, 2)
        composite, off_x, off_y = build_composite(
            self._store, center_tx, center_ty, self._zoom, comp_radius
        )
        if composite is None:
            return None, 0.0, debug

        debug["composite_offset_x"] = off_x
        debug["composite_offset_y"] = off_y

        # Dynamically compute target scale based on current altitude
        target_w, target_h = compute_query_scale(
            altitude_m, self._fov, self._cam_w, self._cam_h, self._lat_hint, self._zoom
        )
        debug["target_w"] = target_w
        debug["target_h"] = target_h

        # CLAHE-equalize composite
        comp_gray = cv2.cvtColor(composite, cv2.COLOR_BGR2GRAY)
        comp_gray_eq = _clahe.apply(comp_gray)

        # --- Strategy 1: NCC Template Matching (season-invariant, PRIMARY) ---
        logger.info("[TRY] NCC Template Match on Composite")
        best_ncc_score = 0.0
        best_ncc_loc = None
        best_ncc_sw = target_w
        best_ncc_sh = target_h

        for scale_factor in [0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3]:
            sw = max(32, int(target_w * scale_factor))
            sh = max(24, int(target_h * scale_factor))
            if sw >= comp_gray_eq.shape[1] or sh >= comp_gray_eq.shape[0]:
                continue
            query_s = cv2.resize(query_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
            query_gray = _clahe.apply(cv2.cvtColor(query_s, cv2.COLOR_BGR2GRAY))

            result = cv2.matchTemplate(comp_gray_eq, query_gray, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(result)

            if max_val > best_ncc_score:
                best_ncc_score = max_val
                best_ncc_loc = max_loc
                best_ncc_sw = sw
                best_ncc_sh = sh

        if best_ncc_score >= 0.28 and best_ncc_loc is not None:
            match_cx = best_ncc_loc[0] + best_ncc_sw // 2
            match_cy = best_ncc_loc[1] + best_ncc_sh // 2

            base_tx = center_tx - comp_radius
            base_ty = center_ty - comp_radius
            tile_dx = match_cx // TILE_SIZE
            tile_dy = match_cy // TILE_SIZE
            sub_px = match_cx % TILE_SIZE
            sub_py = match_cy % TILE_SIZE
            abs_tx = base_tx + tile_dx
            abs_ty = base_ty + tile_dy

            lat, lon = pixel_to_lat_lon(sub_px, sub_py, abs_tx, abs_ty, self._zoom)
            debug["strategy"] = f"ncc(score={best_ncc_score:.2f})"
            return (lat, lon), best_ncc_score, debug

        # --- Strategy 2: ORB feature matching (works when seasons match) ---
        logger.info("[TRY] ORB Feature Match on Composite")
        query_scaled = cv2.resize(query_bgr, (target_w, target_h), interpolation=cv2.INTER_AREA)
        H, conf, good_matches, kp_q, kp_c = match_orb_composite(
            query_scaled, comp_gray_eq, lowe_ratio=0.85, ransac_reproj=4.0
        )

        h_valid = False
        if H is not None and len(good_matches) >= 8:
            det = np.linalg.det(H[:2, :2])
            if 0.3 < abs(det) < 3.0:
                sv = np.linalg.svd(H[:2, :2], compute_uv=False)
                if sv[-1] > 1e-6 and sv[0] / sv[-1] < 10.0:
                    h_valid = True

        if H is not None and h_valid and conf >= self._threshold:
            pos = self._homography_to_latlon(H, query_scaled, center_tx, center_ty, off_x, off_y)
            debug.update({
                "strategy": "orb",
                "H": H,
                "good_matches": good_matches,
                "kp_q": kp_q,
                "kp_t": kp_c,
            })
            return pos, conf, debug

        # --- Strategy 3: Edge template matching ---
        logger.info("[TRY] Edge Template Match on Composite")
        edge_score, edge_loc = match_template_edges(query_scaled, comp_gray)
        if edge_score >= 0.25:
            match_px = edge_loc[0] + target_w // 2
            match_py = edge_loc[1] + target_h // 2
            base_tx = center_tx - comp_radius
            base_ty = center_ty - comp_radius
            tile_dx = match_px // TILE_SIZE
            tile_dy = match_py // TILE_SIZE
            sub_px = match_px % TILE_SIZE
            sub_py = match_py % TILE_SIZE
            target_tx = base_tx + tile_dx
            target_ty = base_ty + tile_dy
            lat, lon = pixel_to_lat_lon(sub_px, sub_py, target_tx, target_ty, self._zoom)
            scaled_conf = min(1.0, edge_score * 1.5)
            if scaled_conf >= self._threshold:
                debug["strategy"] = "edge_template"
                return (lat, lon), scaled_conf, debug

        debug["strategy"] = "no_lock"
        return None, max(best_ncc_score, conf, edge_score), debug

    def _homography_to_latlon(
        self,
        H: np.ndarray,
        query_scaled: np.ndarray,
        center_tx: int,
        center_ty: int,
        offset_x: int,
        offset_y: int,
    ) -> Optional[Tuple[float, float]]:
        """Convert homography center point to lat/lon via composite→tile mapping."""
        h, w = query_scaled.shape[:2]
        center_pt = np.float32([[w / 2.0, h / 2.0, 1.0]]).T
        mapped = H @ center_pt
        if abs(mapped[2, 0]) < 1e-6:
            return None
        mapped = mapped / mapped[2, 0]
        comp_x, comp_y = mapped[0, 0], mapped[1, 0]

        # Convert composite pixel to absolute tile + sub-tile pixel
        base_tx = center_tx - self._comp_radius
        base_ty = center_ty - self._comp_radius

        tile_dx = int(comp_x) // TILE_SIZE
        tile_dy = int(comp_y) // TILE_SIZE
        sub_px = comp_x - tile_dx * TILE_SIZE
        sub_py = comp_y - tile_dy * TILE_SIZE

        abs_tx = base_tx + tile_dx
        abs_ty = base_ty + tile_dy

        lat, lon = pixel_to_lat_lon(sub_px, sub_py, abs_tx, abs_ty, self._zoom)
        return lat, lon

    @property
    def target_size(self) -> Tuple[int, int]:
        """Target query dimensions (width, height) at tile GSD."""
        return self._target_w, self._target_h
        return self._target_w, self._target_h
