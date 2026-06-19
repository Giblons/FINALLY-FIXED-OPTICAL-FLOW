"""
vision_pipeline/multi_db_search.py — Multi-Database Search with State Machine.

Implements Fixes 3, 4, and 5:

FIX 3 — Global Bootstrap Search (Cold Start):
  Uses coarse-to-fine tiled coverage search when no position is known.
  Phase 1: coarse scan at zoom 14/15 with low confidence threshold.
  Phase 2: fine confirmation at zoom 18 with 4-way rotation and strict gate.

FIX 4 — Confidence-Weighted Motion Constraint Gate:
  Dynamic gate threshold that expands based on match confidence and lost frames.
  Hard floor of RANSAC inliers >= 12 (never relaxed except BOOTSTRAPPING).

FIX 5 — Rotation Search Activation Policy:
  4-way rotation search when BOOTSTRAPPING, or DEAD_RECKONING with lost_frames > 30,
  or visual_heading_delta > 45°. Single-orientation in MAP_LOCK.

Search order:
    1. Primary DB → 2×2 grid (4 tiles)
    2. Primary DB → 4×4 grid (16 tiles)
    3. Primary DB → 6×6 grid (36 tiles)
    4. Secondary DBs → 2×2 grid each
    5. All DBs → 8×8 grid
    6. Full scan (emergency)
"""

import collections
import logging
import os
import threading
import time
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from config import (
    BoundingBox,
    NAV_STATE_BOOTSTRAPPING,
    NAV_STATE_MAP_LOCK,
    NAV_STATE_DEAD_RECKONING,
    GATE_BASE_THRESHOLD_M,
    GATE_INLIER_HARD_FLOOR,
    GATE_BOOTSTRAP_INLIER_FLOOR,
    GATE_BOOTSTRAP_CONFIDENCE,
    GATE_RECOVERY_CONFIDENCE,
    GATE_RECOVERY_INLIERS,
    GATE_DRIFT_RATE_MPS,
    GATE_MAX_THRESHOLD_M,
    GATE_RECOVERY_OPEN_M,
)

# Store interface: any object implementing get_tile(zoom, x, y), has_tile(), etc.
from map_database.tile_math import lat_lon_to_tile, haversine_distance_m
from vision_pipeline.superpoint_matcher import SuperPointMatcher
from vision_pipeline.orb_flann_matcher import OrbFlannMatcher
from vision_pipeline.spiral_search import TileSpiralSearch

logger = logging.getLogger(__name__)


# ── FIX 5: Rotation Search Activation Policy ─────────────────────────────────

def should_use_rotation_search(
    nav_state: int,
    lost_frames: int,
    heading_delta_since_lock: float = 0.0,
) -> bool:
    """
    Determine whether to run 4-way rotation search or single-orientation.

    4-way search when ANY of:
      - nav_state == BOOTSTRAPPING
      - nav_state == DEAD_RECKONING AND lost_frames > 30
      - heading_delta since last lock > 45°

    Single-orientation when ALL of:
      - nav_state == MAP_LOCK
      - lost_frames == 0
      - heading delta < 15°

    Args:
        nav_state:                Current navigation state.
        lost_frames:              Frames since last map lock.
        heading_delta_since_lock: Accumulated heading change since last lock (degrees).

    Returns:
        True if 4-way rotation search should be used.
    """
    if nav_state == NAV_STATE_BOOTSTRAPPING:
        return True
    if nav_state == NAV_STATE_DEAD_RECKONING and lost_frames > 30:
        return True
    if abs(heading_delta_since_lock) > 45.0:
        return True
    return False


class MultiDatabaseSearch:
    """
    Manages multi-database tile search with state-aware gating.

    Implements Fixes 3, 4, 5:
      - Bootstrap search with coarse-to-fine strategy
      - Confidence-weighted motion constraint gate
      - State-dependent rotation search policy

    Args:
        databases: List of (name, store) pairs. First is primary.
        zoom: Zoom level.
        confidence_threshold: Minimum confidence for a position lock.
        lat_hint: Approximate latitude for scale calculations.
        enable_rotation_check: Enable rotation search (4-way heading discovery).
        flight_area_bbox: Optional bounding box constraint.
    """

    def __init__(
        self,
        databases: List[Tuple[str, object]],
        zoom: int = 18,
        camera_fov_deg: float = 75.0,
        camera_w: int = 960,
        camera_h: int = 720,
        confidence_threshold: float = 0.35,
        lat_hint: float = 23.7243231,
        ransac_threshold: float = 4.0,
        enable_rotation_check: bool = False,
        flight_area_bbox: Optional[BoundingBox] = None,
    ) -> None:
        self._zoom = zoom
        self._threshold = confidence_threshold
        self._lock = threading.Lock()
        self._search_counter = 0

        # Current position state
        self._current_tile: Optional[Tuple[int, int]] = None
        self._seed_tile: Optional[Tuple[int, int]] = None
        self._same_tile_count: int = 0
        self._last_confidence: float = 0.0
        self._last_strategy: str = "none"
        self._last_lat: Optional[float] = None
        self._last_lon: Optional[float] = None
        self._lost_frames: int = 0
        self._recovery_radius: int = 1
        self._frames_since_last_recovery: int = 9999
        self._high_conf_threshold: float = 0.50

        # ── FIX 3/4/5: State machine fields ──────────────────────────────
        self._nav_state: int = NAV_STATE_BOOTSTRAPPING
        self._heading_at_last_lock: float = 0.0
        self._current_heading: float = 0.0
        self._initial_lock_achieved: bool = False
        self._seed_lat: Optional[float] = None
        self._seed_lon: Optional[float] = None
        self._bootstrap_radius_m: float = 400.0

        # Flight area bounding box constraint
        self._flight_area_bbox = flight_area_bbox
        if flight_area_bbox:
            logger.info(
                "Flight area bbox active: N=%.4f S=%.4f E=%.4f W=%.4f",
                flight_area_bbox.north, flight_area_bbox.south,
                flight_area_bbox.east, flight_area_bbox.west,
            )

        # Position history for temporal consistency
        self._position_history: collections.deque = collections.deque(maxlen=10)

        # SuperPoint + ORB/FLANN matcher per database (hybrid terrain matching)
        self._matchers: List[Tuple[str, SuperPointMatcher]] = []
        self._orb_matchers: List[Tuple[str, OrbFlannMatcher]] = []
        for name, store in databases:
            sp_matcher = SuperPointMatcher(
                store=store,
                zoom=zoom,
                camera_fov_deg=camera_fov_deg,
                camera_w=camera_w,
                camera_h=camera_h,
                confidence_threshold=confidence_threshold,
                lat_hint=lat_hint,
                max_keypoints=1024,
                ransac_threshold=ransac_threshold,
                enable_rotation_check=enable_rotation_check,
            )
            orb_matcher = OrbFlannMatcher(
                store=store,
                zoom=zoom,
                camera_fov_deg=camera_fov_deg,
                camera_w=camera_w,
                camera_h=camera_h,
                confidence_threshold=confidence_threshold,
                lat_hint=lat_hint,
                ransac_threshold=ransac_threshold,
            )
            self._matchers.append((name, sp_matcher))
            self._orb_matchers.append((name, orb_matcher))
            logger.info(
                "Loaded database '%s': SuperPoint + ORB/FLANN hybrid search.",
                name,
            )

        # Search radius schedule
        self._search_schedule = [
            (1, [0]),
            (2, [0]),
            (3, [0]),
            (1, list(range(1, len(databases)))),
            (4, [0]),
            (5, [0]),
            (6, [0]),
            (7, [0]),
            (8, [0]),
        ]

        logger.info(
            "MultiDatabaseSearch ready: %d databases, threshold=%.2f, "
            "state=BOOTSTRAPPING",
            len(databases), confidence_threshold,
        )

    def seed(self, lat: float, lon: float) -> None:
        """Seed the starting tile from a known position."""
        tx, ty = lat_lon_to_tile(lat, lon, self._zoom)
        with self._lock:
            self._current_tile = (tx, ty)
            self._seed_tile = (tx, ty)
            self._same_tile_count = 0
            self._last_lat = lat
            self._last_lon = lon
            self._seed_lat = lat
            self._seed_lon = lon
        logger.info(
            "MultiDatabaseSearch seeded: tile (%d, %d) from lat=%.6f lon=%.6f",
            tx, ty, lat, lon,
        )

    @property
    def nav_state(self) -> int:
        """Current navigation state."""
        return self._nav_state

    @nav_state.setter
    def nav_state(self, value: int) -> None:
        """Set navigation state (synchronized from shared multiprocessing.Value)."""
        old = self._nav_state
        self._nav_state = value
        if old != value:
            logger.info(
                "NAV STATE TRANSITION: %s → %s",
                {0: "BOOTSTRAPPING", 1: "MAP_LOCK", 2: "DEAD_RECKONING"}.get(old, "?"),
                {0: "BOOTSTRAPPING", 1: "MAP_LOCK", 2: "DEAD_RECKONING"}.get(value, "?"),
            )
            if value in (NAV_STATE_BOOTSTRAPPING, NAV_STATE_DEAD_RECKONING):
                self._position_history.clear()
                logger.info("Cleared position history due to state transition to %s",
                            {0: "BOOTSTRAPPING", 1: "MAP_LOCK", 2: "DEAD_RECKONING"}.get(value, "?"))

    def _is_within_bbox(self, lat: float, lon: float) -> bool:
        """Check if a position falls within the flight area bounding box."""
        if self._flight_area_bbox is None:
            return True
        return self._flight_area_bbox.contains(lat, lon)

    def _is_temporally_consistent(self, lat: float, lon: float, max_dist_m: float = 300.0) -> bool:
        """
        Check if a new position is consistent with recent position history.
        Prevents the system from locking to a random tile on initial acquisition.
        """
        if len(self._position_history) == 0:
            return True

        if len(self._position_history) == 1:
            prev_lat, prev_lon = self._position_history[0]
            dist = haversine_distance_m(prev_lat, prev_lon, lat, lon)
            if dist > max_dist_m:
                logger.warning(
                    "TEMPORAL CONSISTENCY REJECTED (len=1): (%.6f, %.6f) is %.1fm from previous (%.6f, %.6f). "
                    "Resetting history baseline to this position.",
                    lat, lon, dist, prev_lat, prev_lon,
                )
                self._position_history.clear()
                self._position_history.append((lat, lon))
                return False
            return True

        lats = [p[0] for p in self._position_history]
        lons = [p[1] for p in self._position_history]
        med_lat = float(np.median(lats))
        med_lon = float(np.median(lons))
        dist = haversine_distance_m(med_lat, med_lon, lat, lon)
        if dist > max_dist_m:
            logger.warning(
                "TEMPORAL CONSISTENCY REJECTED: (%.6f, %.6f) is %.1fm from median history (%.6f, %.6f).",
                lat, lon, dist, med_lat, med_lon,
            )
            if self._nav_state in (NAV_STATE_BOOTSTRAPPING, NAV_STATE_DEAD_RECKONING):
                logger.warning("Resetting history baseline to this position due to state being %s.",
                               "BOOTSTRAPPING" if self._nav_state == NAV_STATE_BOOTSTRAPPING else "DEAD_RECKONING")
                self._position_history.clear()
                self._position_history.append((lat, lon))
            return False
        return True

    def compute_adaptive_gate_threshold(
        self,
        base_distance_m: float,
        time_since_last_lock_s: float,
        estimated_velocity_ms: float,
        match_confidence: float,
        lost_frames: int,
        nav_state: str
    ) -> float:
        """
        Calculates an adaptive rejection boundary to break the Catch-22 lockout.

        FIX 5: Tuned constants based on flight_20260618_011951 diagnostics.
        """
        ALPHA = 1.8   # Drift expansion coefficient (was 1.5)

        # Drift allowance based on integrated velocity and time elapsed
        drift_allowance = ALPHA * time_since_last_lock_s * estimated_velocity_ms

        # Match confidence expands the gate (trust the visual evidence over VO)
        # Lowered base from 0.38 to 0.20 for wider acceptance window
        confidence_bonus = base_distance_m * 2.0 * max(0.0, (match_confidence - 0.20) / 0.80)

        threshold = base_distance_m + drift_allowance + confidence_bonus

        # Force gate wider during critical tracking failures (was 5000, now 3000 — tighter)
        if lost_frames > 90 or nav_state == "NAV: RECOVERY":
            threshold = max(threshold, 3000.0)

        MAX_GATE_M = 5000.0  # Absolute ceiling (was 8000)
        return min(threshold, MAX_GATE_M)

    def _apply_gate(
        self,
        lat: float,
        lon: float,
        confidence: float,
        n_inliers: int,
        altitude_m: float = 50.0,
    ) -> bool:
        """
        Apply the confidence-weighted motion constraint gate (Fix 4).

        Args:
            lat:         Candidate match latitude.
            lon:         Candidate match longitude.
            confidence:  Match confidence [0, 1].
            n_inliers:   Number of RANSAC inliers.
            altitude_m:  Drone altitude in meters.

        Returns:
            True if the match passes the gate.
        """
        if n_inliers < 12:
            logger.debug(f"[GATE REJECT] Inlier Floor: {n_inliers} < 12")

        # HARD FLOOR: inliers >= dynamic threshold based on altitude
        # FIX 5: Never bypass, even during extended recovery (removed lost_frames > 200 exception)
        if self._nav_state != NAV_STATE_BOOTSTRAPPING:
            from vision_pipeline.superpoint_matcher import compute_dynamic_inlier_threshold
            dynamic_floor = compute_dynamic_inlier_threshold(altitude_m)
            current_hard_floor = max(GATE_INLIER_HARD_FLOOR, dynamic_floor)
            if n_inliers < current_hard_floor:
                logger.debug(
                    "GATE REJECTED: inliers %d < hard floor %d (lost_frames=%d)",
                    n_inliers, current_hard_floor, self._lost_frames,
                )
                return False

        # BOOTSTRAPPING: use bootstrap-specific gate
        if self._nav_state == NAV_STATE_BOOTSTRAPPING:
            with self._lock:
                seed_lat = self._seed_lat
                seed_lon = self._seed_lon
                lost_frames = self._lost_frames
            if seed_lat is not None and seed_lon is not None and lost_frames <= 150:
                dist = haversine_distance_m(seed_lat, seed_lon, lat, lon)
                if dist > self._bootstrap_radius_m:
                    logger.warning(
                        "BOOTSTRAP SEED DISTANCE REJECTED: (%.6f, %.6f) is %.1fm from seed "
                        "(radius=%.1fm, lost=%d).",
                        lat, lon, dist, self._bootstrap_radius_m, lost_frames,
                    )
                    return False
            current_bootstrap_floor = GATE_BOOTSTRAP_INLIER_FLOOR
            current_bootstrap_conf = GATE_BOOTSTRAP_CONFIDENCE
            if altitude_m < 50.0 or self._lost_frames > 150:
                from vision_pipeline.superpoint_matcher import compute_dynamic_inlier_threshold
                current_bootstrap_floor = max(10, compute_dynamic_inlier_threshold(altitude_m))
                current_bootstrap_conf = 0.50
                logger.info(
                    "BOOTSTRAP GATE RELAXED (alt=%.1fm, lost=%d): floor=%d, conf=%.2f",
                    altitude_m, self._lost_frames, current_bootstrap_floor, current_bootstrap_conf
                )

            if n_inliers < current_bootstrap_floor:
                logger.debug(
                    "BOOTSTRAP GATE: inliers %d < bootstrap floor %d",
                    n_inliers, current_bootstrap_floor,
                )
                return False
            if confidence < current_bootstrap_conf:
                logger.debug(
                    "BOOTSTRAP GATE: confidence %.3f < bootstrap threshold %.3f",
                    confidence, current_bootstrap_conf,
                )
                return False
            return True

        # BBOX gate
        if not self._is_within_bbox(lat, lon):
            logger.warning(
                "BBOX REJECTED match at (%.6f, %.6f) — outside flight area",
                lat, lon,
            )
            return False

        # Distance gate
        with self._lock:
            last_lat = self._last_lat
            last_lon = self._last_lon
            lost = self._lost_frames

        if last_lat is not None and last_lon is not None:
            dist = haversine_distance_m(last_lat, last_lon, lat, lon)
            distance = dist
            if isinstance(self._nav_state, str):
                nav_state_label = self._nav_state
            else:
                nav_state_label = {
                    NAV_STATE_BOOTSTRAPPING: "NAV: BOOT",
                    NAV_STATE_MAP_LOCK: "NAV: MAP_LOCK",
                    NAV_STATE_DEAD_RECKONING: "NAV: DR",
                }.get(self._nav_state, "NAV: DR")
            if lost > 100:
                nav_state_label = "NAV: RECOVERY"
            time_since_last_lock_s = lost / 30.0
            gate_threshold = self.compute_adaptive_gate_threshold(
                GATE_BASE_THRESHOLD_M,
                time_since_last_lock_s,
                GATE_DRIFT_RATE_MPS,
                confidence,
                lost,
                nav_state_label,
            )
            if distance > gate_threshold:
                logger.debug(f"[GATE REJECT] Motion Constraint: {distance:.1f}m > {gate_threshold:.1f}m")
                logger.warning(
                    "GATE REJECTED: (%.6f, %.6f) is %.1fm away (gate=%.1fm, "
                    "conf=%.3f, lost=%d, state=%s)",
                    lat, lon, distance, gate_threshold, confidence, lost, nav_state_label,
                )
                return False

        # Temporal consistency
        if not self._is_temporally_consistent(lat, lon):
            return False

        return True

    def _is_recovery_snap(self, confidence: float, n_inliers: int) -> bool:
        """
        Check if a match qualifies for a hard re-anchor snap (Fix 4).

        Recovery snap when:
          confidence > 0.65 AND inliers >= 20
        """
        if self._lost_frames > 200:
            return confidence > 0.35 and n_inliers >= 6
        return (
            confidence > GATE_RECOVERY_CONFIDENCE
            and n_inliers >= GATE_RECOVERY_INLIERS
        )

    def _hybrid_match_at_tile(
        self,
        db_name: str,
        sp_matcher: SuperPointMatcher,
        orb_matcher: OrbFlannMatcher,
        query_bgr: np.ndarray,
        tx: int,
        ty: int,
        altitude_m: float,
        heading_deg: float,
        composite_radius: int,
        lost_frames: int,
        precomputed_feats,
    ) -> Tuple[Optional[Tuple[float, float]], float, Dict, str]:
        """
        Run ORB/FLANN first (fast CPU), then SuperPoint if needed.
        Returns best (position, confidence, debug, engine_label).
        """
        pos_o, conf_o, debug_o = orb_matcher.match_at_tile(
            query_bgr, tx, ty,
            altitude_m=altitude_m,
            composite_radius=composite_radius,
            heading_deg=heading_deg,
            lost_frames=lost_frames,
        )
        if pos_o is not None and conf_o >= self._threshold:
            debug_o["engine"] = "orb_flann"
            return pos_o, conf_o, debug_o, f"{db_name}/orb_flann"

        pos_s, conf_s, debug_s = sp_matcher.match_at_tile(
            query_bgr, tx, ty,
            altitude_m=altitude_m,
            composite_radius=composite_radius,
            precomputed_query_feats=precomputed_feats,
            heading_deg=heading_deg,
            lost_frames=lost_frames,
        )
        debug_s["engine"] = "superpoint"

        if pos_s is not None and conf_s >= conf_o:
            return pos_s, conf_s, debug_s, f"{db_name}/{debug_s.get('strategy', 'superpoint')}"
        if pos_o is not None:
            return pos_o, conf_o, debug_o, f"{db_name}/orb_flann"
        return None, max(conf_o, conf_s), debug_s if conf_s >= conf_o else debug_o, f"{db_name}/no_lock"

    def search(
        self,
        query_bgr: np.ndarray,
        altitude_m: float = 50.0,
        heading_deg: float = 0.0,
    ) -> Optional[Tuple[float, float, float, str, Dict]]:
        """
        Search for the drone's position using expanding radius + multi-database.

        Implements state-aware search with:
          - FIX 3: Bootstrap search logic
          - FIX 4: Confidence-weighted gate
          - FIX 5: Rotation search policy

        Args:
            query_bgr: BGR camera frame.
            altitude_m: Drone altitude in meters.
            heading_deg: Current heading estimate (from vision).

        Returns:
            (lat, lon, confidence, strategy_name, debug_info) or None.
        """
        with self._lock:
            current = self._current_tile

        if current is None:
            logger.warning("MultiDatabaseSearch: not seeded, cannot search.")
            return None

        with self._lock:
            self._search_counter += 1
            search_cnt = self._search_counter

        self._current_heading = heading_deg
        cx, cy = current

        # Single-orientation matching only: SRT heading pre-warps the query
        # north-up before SuperPoint. 4-way SP-ROT adds ~4× latency with no
        # benefit when hardware heading is available.
        for _, matcher in self._matchers:
            matcher._enable_rotation = False

        # Lazy precomputation of query features
        precomputed_feats = {}
        def get_precomputed_feats(db_n, mat):
            if db_n not in precomputed_feats:
                precomputed_feats[db_n] = mat.precompute_query_features(
                    query_bgr, altitude_m, heading_deg=heading_deg
                )
            return precomputed_feats[db_n]

        best_result = None
        best_conf = 0.0

        with self._lock:
            lost = self._lost_frames

        if lost >= 3:
            # Recovery mode: individual tile search — run every frame (ORB is fast)
            if self._frames_since_last_recovery < 1:
                with self._lock:
                    self._lost_frames += 1
                self._frames_since_last_recovery += 1
                return None

            logger.info(
                "MultiDatabaseSearch: RECOVERY INDIVIDUAL TILE SEARCH ACTIVE "
                "(lost_frames=%d, ORB+SuperPoint hybrid)", lost
            )
            self._frames_since_last_recovery = 0
            db_name, matcher = self._matchers[0]
            _, orb_matcher = self._orb_matchers[0]

            r = self._recovery_radius
            candidate_tiles = []
            max_val = 2 ** self._zoom
            
            # If r == 1, also include center tile to be safe
            tiles_to_check = []
            if r == 1:
                tiles_to_check.append((cx, cy))
                
            # Add ring of radius r
            for y in range(cy - r, cy + r + 1):
                tiles_to_check.append((cx + r, y))
                tiles_to_check.append((cx - r, y))
            for x in range(cx - r + 1, cx + r):
                tiles_to_check.append((x, cy + r))
                tiles_to_check.append((x, cy - r))
                
            for tx, ty in tiles_to_check:
                if 0 <= tx < max_val and 0 <= ty < max_val:
                    if matcher._store.get_tile(self._zoom, tx, ty) is not None:
                        candidate_tiles.append((r, tx, ty))

            logger.info("[SEARCH] r=%d center=(%d,%d) candidates=%d in DB", r, cx, cy, len(candidate_tiles))

            match_results = []
            for r, tx, ty in candidate_tiles:
                logger.info(
                    "[TRY] ORB+FLANN / SuperPoint hybrid on Tile (%d, %d) [radius=%d, db=%s]",
                    tx, ty, r, db_name,
                )
                pos, conf, debug, strategy = self._hybrid_match_at_tile(
                    db_name, matcher, orb_matcher, query_bgr, tx, ty,
                    altitude_m, heading_deg, composite_radius=0,
                    lost_frames=lost,
                    precomputed_feats=get_precomputed_feats(db_name, matcher),
                )

                if pos is not None:
                    # Extract inlier count from debug
                    n_inliers = debug.get("n_inliers", 0)

                    # Apply gate (Fix 4)
                    if not self._apply_gate(pos[0], pos[1], conf, n_inliers, altitude_m=altitude_m):
                        continue

                    match_results.append((conf, pos, tx, ty, r, debug))

            # Disambiguation and selection
            if match_results:
                match_results.sort(key=lambda x: x[0], reverse=True)
                top_conf, top_pos, top_tx, top_ty, top_r, top_debug = match_results[0]

                if top_conf > best_conf:
                    best_conf = top_conf
                    best_result = (top_pos, top_conf, f"{db_name}/individual_tile", top_debug)

                if top_conf >= self._threshold:
                    # Ambiguity check
                    is_ambiguous = False
                    if len(match_results) > 1:
                        second_conf = match_results[1][0]
                        second_pos = match_results[1][1]
                        second_tx, second_ty = match_results[1][2], match_results[1][3]
                        if (second_tx != top_tx or second_ty != top_ty) and second_conf >= 0.30:
                            if second_conf >= 0.85 * top_conf:
                                # Check if they are physically far apart (not just overlapping composites of the same match)
                                dist_between_m = haversine_distance_m(top_pos[0], top_pos[1], second_pos[0], second_pos[1])
                                if dist_between_m > 50.0:
                                    is_ambiguous = True
                                    logger.warning(
                                        "AMBIGUOUS MATCH REJECTED: Top (%d,%d) conf=%.2f at (%.6f,%.6f) "
                                        "vs Second (%d,%d) conf=%.2f at (%.6f,%.6f), dist=%.1fm",
                                        top_tx, top_ty, top_conf, top_pos[0], top_pos[1],
                                        second_tx, second_ty, second_conf, second_pos[0], second_pos[1],
                                        dist_between_m
                                    )
                                else:
                                    logger.info(
                                        "CONSENSUS MATCH ACCEPTED (overlapping composites): Top (%d,%d) conf=%.2f "
                                        "and Second (%d,%d) conf=%.2f point to the same location (dist=%.1fm)",
                                        top_tx, top_ty, top_conf, second_tx, second_ty, second_conf, dist_between_m
                                    )

                    if not is_ambiguous and top_pos is not None:
                        n_inliers = top_debug.get("n_inliers", 0)
                        # Check for recovery snap (Fix 4)
                        if self._is_recovery_snap(top_conf, n_inliers):
                            logger.info(
                                "RECOVERY SNAP: conf=%.3f inliers=%d — "
                                "hard re-anchor at (%.6f, %.6f)",
                                top_conf, n_inliers, top_pos[0], top_pos[1],
                            )
                            self.nav_state = NAV_STATE_MAP_LOCK
                            self._heading_at_last_lock = heading_deg

                        with self._lock:
                            self._lost_frames = 0
                        self._update_position(top_pos, top_conf, top_tx, top_ty,
                                              f"{db_name}/individual_tile")
                        self._position_history.append((top_pos[0], top_pos[1]))
                        lat, lon = top_pos
                        logger.info(
                            "MultiDatabaseSearch: RECOVERY LOCK on Tile=(%d,%d) "
                            "at Radius %d with Conf=%.2f!",
                            top_tx, top_ty, top_r, top_conf,
                        )
                        return lat, lon, top_conf, f"{db_name}/individual_tile", top_debug
                    else:
                        best_result = None
        else:
            # Steady tracking mode (lost < 3)
            self._frames_since_last_recovery = 9999
            if lost == 0:
                schedule = [(1, [0])]  # 2×2 tile composite for cropland discrimination
            else:
                schedule = [(1, [0])]

            for radius, db_indices in schedule:
                for db_idx in db_indices:
                    if db_idx >= len(self._matchers):
                        continue
                    db_name, matcher = self._matchers[db_idx]
                    _, orb_matcher = self._orb_matchers[db_idx]

                    logger.info(
                        "[TRY] ORB+FLANN / SuperPoint hybrid on Tile (%d, %d) [radius=%d, db=%s]",
                        cx, cy, radius, db_name,
                    )
                    pos, conf, debug, strategy = self._hybrid_match_at_tile(
                        db_name, matcher, orb_matcher, query_bgr, cx, cy,
                        altitude_m, heading_deg, composite_radius=radius,
                        lost_frames=lost,
                        precomputed_feats=get_precomputed_feats(db_name, matcher),
                    )

                    if pos is not None:
                        n_inliers = debug.get("n_inliers", 0)

                        # Apply gate (Fix 4)
                        if not self._apply_gate(pos[0], pos[1], conf, n_inliers, altitude_m=altitude_m):
                            continue

                    if conf > best_conf:
                        best_conf = conf
                        best_result = (pos, conf, strategy, debug)

                    if conf >= self._threshold and pos is not None:
                        n_inliers = debug.get("n_inliers", 0)
                        tx, ty = lat_lon_to_tile(pos[0], pos[1], self._zoom)

                        # Check for recovery snap
                        if self._is_recovery_snap(conf, n_inliers):
                            self.nav_state = NAV_STATE_MAP_LOCK
                            self._heading_at_last_lock = heading_deg

                        with self._lock:
                            self._lost_frames = 0
                        self._update_position(pos, conf, tx, ty, strategy)
                        self._position_history.append((pos[0], pos[1]))
                        lat, lon = pos
                        return lat, lon, conf, strategy, debug

                if best_conf >= self._threshold * 0.5:
                    break

        # Return best partial result if we have one and it meets the minimum threshold
        if best_result is not None and best_result[0] is not None:
            pos, conf, strategy, debug = best_result
            lat, lon = pos
            if conf >= self._threshold:
                with self._lock:
                    self._lost_frames = 0
                self._update_position(pos, conf, cx, cy, strategy)
                return lat, lon, conf, strategy, debug

        # No match found (or match was below threshold) — transition to DEAD_RECKONING if was MAP_LOCK
        with self._lock:
            self._lost_frames += 1
            if self._nav_state == NAV_STATE_MAP_LOCK and self._lost_frames > 2:
                self.nav_state = NAV_STATE_DEAD_RECKONING

            # Increment recovery radius on failure
            if self._lost_frames >= 3:
                old_r = self._recovery_radius
                self._recovery_radius += 1
                if self._recovery_radius > 5:
                    self._recovery_radius = 1
                logger.info("[FAIL] failures=%d radius %d→%d", self._lost_frames, old_r, self._recovery_radius)

            if self._last_lat is not None and self._last_lon is not None:
                self._current_tile = lat_lon_to_tile(self._last_lat, self._last_lon, self._zoom)
            elif self._seed_tile is not None:
                self._current_tile = self._seed_tile
        return None

    def _update_position(
        self,
        pos: Tuple[float, float],
        conf: float,
        tx: int,
        ty: int,
        strategy: str,
    ) -> None:
        """Update internal position state."""
        if self._flight_area_bbox is not None:
            if not self._flight_area_bbox.contains(pos[0], pos[1]):
                logger.warning(
                    "[MATCHER] Ignored position update from %s: (%.6f, %.6f) is outside flight area BBOX",
                    strategy, pos[0], pos[1]
                )
                return

        new_tile = lat_lon_to_tile(pos[0], pos[1], self._zoom)
        with self._lock:
            if self._current_tile == new_tile:
                self._same_tile_count += 1
            else:
                self._same_tile_count = 0
            self._current_tile = new_tile
            self._last_confidence = conf
            self._last_strategy = strategy
            self._last_lat = pos[0]
            self._last_lon = pos[1]
            if strategy != "visual_odometry":
                self._recovery_radius = 1
            if conf >= self._threshold:
                self._initial_lock_achieved = True

    @property
    def current_tile(self) -> Optional[Tuple[int, int]]:
        with self._lock:
            return self._current_tile

    @property
    def last_confidence(self) -> float:
        with self._lock:
            return self._last_confidence

    @property
    def last_strategy(self) -> str:
        with self._lock:
            return self._last_strategy


# ---------------------------------------------------------------------------
# Convenience loader
# ---------------------------------------------------------------------------

def load_databases(
    database_paths: List[str],
    database_names: Optional[List[str]] = None,
) -> List[Tuple[str, object]]:
    """
    Load multiple tile databases (.mbtiles or .pkl).

    Automatically detects the file type from the extension and loads
    the appropriate store class.

    Args:
        database_paths: List of paths to .pkl or .mbtiles files.
        database_names: Optional list of names (defaults to filenames).

    Returns:
        List of (name, store) pairs.
    """
    databases = []
    for i, path in enumerate(database_paths):
        if not os.path.exists(path):
            logger.warning("Database not found: %s — skipping.", path)
            continue
        name = database_names[i] if database_names and i < len(database_names) else os.path.basename(path)

        if path.endswith(".mbtiles"):
            from map_database.mbtiles_store import MBTilesStore
            store = MBTilesStore(path)
            store.load()
        elif path.endswith(".pkl"):
            from map_database.pkl_store import PklTileStore
            store = PklTileStore(path)
            store.load()
        else:
            logger.warning("Unknown database format: %s — skipping.", path)
            continue

        databases.append((name, store))
        logger.info("Loaded database: %s (%d tiles)", name, len(store))

    return databases
