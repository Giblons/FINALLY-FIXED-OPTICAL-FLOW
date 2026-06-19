"""
vision_pipeline/confidence_gate.py — RANSAC Homography Confidence Gating.

Estimates a homography via RANSAC and computes the inlier ratio as the
confidence score. A match is accepted only if:
  - At least MIN_MATCHES_REQUIRED correspondences are provided.
  - The RANSAC inlier ratio exceeds CONFIDENCE_THRESHOLD (default 0.7).
  - The RANSAC inlier count exceeds the dynamic minimum (altitude-aware).

Returns the homography matrix and inlier mask alongside the confidence score.
"""

import logging
from typing import List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Minimum feature correspondences for RANSAC (OpenCV requires ≥4)
MIN_MATCHES_REQUIRED: int = 4

# RANSAC reprojection error threshold (pixels)
RANSAC_REPROJ_THRESHOLD: float = 5.0

# Default confidence gate (inlier ratio)
DEFAULT_CONFIDENCE_THRESHOLD: float = 0.7

# Default minimum inlier count (overridden dynamically by altitude)
DEFAULT_MIN_INLIERS: int = 12


def compute_min_inliers_for_altitude(altitude_m: float) -> int:
    """
    Compute a dynamic minimum inlier count based on flight altitude.

    At high altitude (>50m), the Ground Sample Distance increases,
    features become smaller, and SuperPoint naturally finds fewer but
    still valid correspondences. Lowering the gate prevents rejecting
    5-8 solid RANSAC inliers that represent genuine map locks.

    Args:
        altitude_m: Flight altitude in meters AGL.

    Returns:
        Minimum number of RANSAC inliers required for acceptance.
    """
    if altitude_m >= 80.0:
        return 6   # High altitude: reduced GSD, fewer features
    elif altitude_m >= 50.0:
        return 8   # Medium-high altitude
    elif altitude_m >= 30.0:
        return 10  # Medium altitude
    else:
        return 12  # Low altitude: rich features, strict gate


class ConfidenceGate:
    """
    RANSAC-based homography estimation with inlier ratio confidence gate.

    Args:
        confidence_threshold: Minimum inlier ratio to accept a homography.
        min_matches:          Minimum number of matches required.
        reproj_threshold:     RANSAC reprojection error threshold in pixels.
        min_inliers:          Minimum absolute inlier count (static fallback).
    """

    def __init__(
        self,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        min_matches: int = MIN_MATCHES_REQUIRED,
        reproj_threshold: float = RANSAC_REPROJ_THRESHOLD,
        min_inliers: int = DEFAULT_MIN_INLIERS,
    ) -> None:
        self._threshold = confidence_threshold
        self._min_matches = min_matches
        self._reproj = reproj_threshold
        self._min_inliers = min_inliers

    def evaluate(
        self,
        matches: List[cv2.DMatch],
        kp_query: List[cv2.KeyPoint],
        kp_tile: List[cv2.KeyPoint],
        altitude_m: float = 0.0,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], float]:
        """
        Estimate homography and compute inlier-ratio confidence.

        Args:
            matches:    List of cv2.DMatch correspondences.
            kp_query:   Keypoints from the query (camera) image.
            kp_tile:    Keypoints from the tile (map) image.
            altitude_m: Current flight altitude in meters (used for dynamic
                        inlier threshold). If 0, uses static min_inliers.

        Returns:
            (H, inlier_mask, confidence)
            - H:            3×3 float64 homography matrix, or None on failure.
            - inlier_mask:  uint8 array (n_matches,) with 1=inlier, 0=outlier.
            - confidence:   Inlier ratio in [0.0, 1.0]. 0.0 if RANSAC failed.
        """
        n = len(matches)

        if n < self._min_matches:
            logger.debug(
                "ConfidenceGate: %d matches < min %d — rejected.",
                n, self._min_matches,
            )
            return None, None, 0.0

        # Extract matched point coordinates
        pts_q = np.float32(
            [kp_query[m.queryIdx].pt for m in matches]
        ).reshape(-1, 1, 2)
        pts_t = np.float32(
            [kp_tile[m.trainIdx].pt for m in matches]
        ).reshape(-1, 1, 2)

        # RANSAC homography estimation
        try:
            H, mask = cv2.findHomography(
                pts_q,
                pts_t,
                method=cv2.RANSAC,
                ransacReprojThreshold=self._reproj,
                maxIters=2000,
                confidence=0.995,
            )
        except cv2.error as exc:
            logger.warning("RANSAC failed: %s", exc)
            return None, None, 0.0

        if H is None or mask is None:
            logger.debug("ConfidenceGate: RANSAC returned None H.")
            return None, None, 0.0

        inlier_count = int(mask.sum())
        confidence = inlier_count / n

        # Dynamic minimum inlier count based on altitude
        min_inliers = (
            compute_min_inliers_for_altitude(altitude_m)
            if altitude_m > 0.0
            else self._min_inliers
        )

        logger.debug(
            "ConfidenceGate: %d/%d inliers → confidence=%.3f "
            "(ratio_threshold=%.3f, min_inliers=%d, alt=%.0fm)",
            inlier_count, n, confidence, self._threshold, min_inliers, altitude_m,
        )

        # Gate 1: Minimum absolute inlier count
        if inlier_count < min_inliers:
            logger.debug(
                "ConfidenceGate: inlier count %d below dynamic minimum %d (alt=%.0fm) — rejected.",
                inlier_count, min_inliers, altitude_m,
            )
            return None, mask, confidence

        # Gate 2: Inlier ratio threshold
        if confidence < self._threshold:
            logger.debug(
                "ConfidenceGate: confidence %.3f below threshold %.3f — rejected.",
                confidence, self._threshold,
            )
            return None, mask, confidence

        return H, mask, confidence

    def is_accepted(self, confidence: float) -> bool:
        """Return True if the given confidence exceeds the threshold."""
        return confidence >= self._threshold

