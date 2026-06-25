"""
vision_pipeline/orb_flann_matcher.py — ORB + FLANN terrain matcher for MBTiles.

Fast CPU matcher used before/alongside SuperPoint in the main navigation path.
Tile is rotated north-up (not the camera frame). Works with any store exposing get_tile().
"""

import logging
import math
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from map_database.tile_math import pixel_to_lat_lon, TILE_SIZE
from vision_pipeline.superpoint_matcher import (
    MIN_MATCH_ALTITUDE_M,
    _as_bgr,
    _rotate_tile_north_up,
    _compute_query_scale,
    build_composite,
    _is_valid_homography,
)

logger = logging.getLogger(__name__)

_orb = cv2.ORB_create(
    nfeatures=4000,
    scaleFactor=1.2,
    nlevels=10,
    edgeThreshold=12,
    patchSize=31,
    fastThreshold=8,
)

_index_params = dict(
    algorithm=6,  # FLANN_INDEX_LSH
    table_number=6,
    key_size=12,
    multi_probe_level=1,
)
_search_params = dict(checks=64)
_flann = cv2.FlannBasedMatcher(_index_params, _search_params)

_clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))


def match_orb_flann(
    query_gray: np.ndarray,
    composite_gray: np.ndarray,
    lowe_ratio: float = 0.75,
    ransac_thresh: float = 4.0,
) -> Tuple[Optional[np.ndarray], float, int, int, list]:
    """
    ORB detect + FLANN kNN + Lowe ratio + RANSAC homography.

    Returns:
        (H, confidence, n_inliers, n_matches, good_matches)
    """
    kp_q, desc_q = _orb.detectAndCompute(query_gray, None)
    kp_c, desc_c = _orb.detectAndCompute(composite_gray, None)

    if desc_q is None or desc_c is None or len(kp_q) < 8 or len(kp_c) < 8:
        return None, 0.0, 0, 0, []

    desc_q = np.asarray(desc_q, dtype=np.uint8)
    desc_c = np.asarray(desc_c, dtype=np.uint8)

    try:
        pairs = _flann.knnMatch(desc_q, desc_c, k=2)
    except cv2.error as exc:
        logger.debug("FLANN match failed: %s", exc)
        return None, 0.0, 0, 0, []

    good = []
    for pair in pairs:
        if len(pair) == 2 and pair[0].distance < lowe_ratio * pair[1].distance:
            good.append(pair[0])

    n_matches = len(good)
    if n_matches < 8:
        return None, 0.0, 0, n_matches, good

    pts_q = np.float32([kp_q[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    pts_c = np.float32([kp_c[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

    try:
        H, mask = cv2.findHomography(
            pts_q, pts_c, cv2.RANSAC, ransac_thresh, maxIters=2000, confidence=0.995,
        )
    except cv2.error:
        return None, 0.0, 0, n_matches, good

    if H is None or mask is None:
        return None, 0.0, 0, n_matches, good

    inliers = int(mask.sum())
    conf = min(1.0, inliers / 24.0)
    inlier_matches = [good[i] for i in range(len(good)) if mask[i]]
    return H, conf, inliers, n_matches, inlier_matches


class OrbFlannMatcher:
    """ORB + FLANN matcher with SuperPoint-compatible match_at_tile() API."""

    def __init__(
        self,
        store,
        zoom: int = 18,
        camera_fov_deg: float = 75.0,
        camera_w: int = 640,
        camera_h: int = 480,
        confidence_threshold: float = 0.35,
        lat_hint: float = 23.45,
        composite_radius: int = 1,
        ransac_threshold: float = 4.0,
        **kwargs,
    ) -> None:
        self._store = store
        self._zoom = zoom
        self._fov = camera_fov_deg
        self._cam_w = camera_w
        self._cam_h = camera_h
        self._threshold = confidence_threshold
        self._lat_hint = lat_hint
        self._comp_radius = composite_radius
        self._ransac_threshold = ransac_threshold

    def precompute_query_features(self, query_bgr, altitude_m, heading_deg=0.0):
        """No-op — ORB is cheap enough to run per tile."""
        return None

    def match_at_tile(
        self,
        query_bgr: np.ndarray,
        center_tx: int,
        center_ty: int,
        altitude_m: float = 50.0,
        composite_radius: Optional[int] = None,
        precomputed_query_feats=None,
        heading_deg: float = 0.0,
        **kwargs,
    ) -> Tuple[Optional[Tuple[float, float]], float, Dict]:
        lost_frames = kwargs.get("lost_frames", 0)
        debug: Dict = {
            "strategy": "none",
            "H": None,
            "good_matches": [],
            "kp_q": [],
            "kp_t": [],
            "center_tx": center_tx,
            "center_ty": center_ty,
            "heading_deg": float(heading_deg) % 360.0,
            "n_matches": 0,
            "n_inliers": 0,
            "rot_deg": 0.0,
        }

        if altitude_m < MIN_MATCH_ALTITUDE_M:
            return None, 0.0, debug

        query_bgr = _as_bgr(query_bgr)
        rad = composite_radius if composite_radius is not None else self._comp_radius
        composite, _, _ = build_composite(self._store, center_tx, center_ty, self._zoom, rad)
        if composite is None:
            return None, 0.0, debug

        q_h, q_w = query_bgr.shape[:2]
        target_w, target_h = _compute_query_scale(
            altitude_m, self._fov, q_w, q_h, self._lat_hint, self._zoom,
        )

        query_small = cv2.resize(query_bgr, (target_w, target_h), interpolation=cv2.INTER_AREA)
        query_gray = cv2.cvtColor(query_small, cv2.COLOR_BGR2GRAY)
        query_eq = _clahe.apply(query_gray)

        comp_gray = cv2.cvtColor(composite, cv2.COLOR_BGR2GRAY)
        comp_eq = _clahe.apply(comp_gray)
        comp_eq = _rotate_tile_north_up(comp_eq, heading_deg)

        min_inliers = 10
        if lost_frames > 200:
            min_inliers = 8

        H, conf, inliers, n_matches, good_matches = match_orb_flann(
            query_eq, comp_eq, ransac_thresh=self._ransac_threshold,
        )
        debug["n_matches"] = n_matches
        debug["n_inliers"] = inliers
        debug["target_w"] = target_w
        debug["target_h"] = target_h

        if H is None or inliers < min_inliers:
            debug["strategy"] = "orb_flann/no_lock"
            return None, conf, debug

        if not _is_valid_homography(
            H, target_w, target_h, comp_eq.shape[1], comp_eq.shape[0], inliers=inliers,
        ):
            debug["strategy"] = "orb_flann/geom_reject"
            return None, conf, debug

        cx_q = target_w / 2.0
        cy_q = target_h / 2.0
        pt = np.float32([[cx_q, cy_q]]).reshape(-1, 1, 2)
        mapped = cv2.perspectiveTransform(pt, H)[0][0]

        # Un-rotate mapped point back to North-up composite frame
        hdg = float(heading_deg) % 360.0
        if hdg != 0.0:
            comp_w = comp_eq.shape[1]
            comp_h = comp_eq.shape[0]
            center_rot = (comp_w / 2.0, comp_h / 2.0)
            rot_mat = cv2.getRotationMatrix2D(center_rot, -hdg, 1.0)
            comp_pt = rot_mat @ np.array([mapped[0], mapped[1], 1.0])
            comp_x = comp_pt[0]
            comp_y = comp_pt[1]
        else:
            comp_x = mapped[0]
            comp_y = mapped[1]

        base_tx = center_tx - rad
        base_ty = center_ty - rad
        tile_dx = int(comp_x) // TILE_SIZE
        tile_dy = int(comp_y) // TILE_SIZE
        sub_px = comp_x - tile_dx * TILE_SIZE
        sub_py = comp_y - tile_dy * TILE_SIZE
        abs_tx = base_tx + tile_dx
        abs_ty = base_ty + tile_dy

        lat, lon = pixel_to_lat_lon(sub_px, sub_py, abs_tx, abs_ty, self._zoom)
        debug["strategy"] = f"orb_flann(inliers={inliers})"
        debug["H"] = H
        debug["matched_tile_img"] = composite

        logger.info(
            "[ORB-FLANN] tile=(%d,%d) matches=%d inliers=%d conf=%.3f",
            center_tx, center_ty, n_matches, inliers, conf,
        )
        return (lat, lon), conf, debug
