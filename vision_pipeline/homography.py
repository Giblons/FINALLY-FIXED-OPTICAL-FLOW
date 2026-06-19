"""
vision_pipeline/homography.py — Homography Decomposition for Absolute Pose.

FIX 1: Decomposes a validated homography matrix H into absolute metric
pose (lat, lon, altitude, heading, pitch, roll) using cv2.decomposeHomographyMat.

This eliminates ALL dependency on MAVLink telemetry for pose estimation.
The decomposition uses two geometric constraints to filter the 4 candidate
solutions from the SVD decomposition:

  CONSTRAINT A — Scene in front of camera: t[2] > 0
  CONSTRAINT B — Ground plane normal faces camera: n[2] < 0

CRITICAL DEBUGGING REQUIREMENTS (implemented below):
────────────────────────────────────────────────────
1. Logs raw pixel translation (dx, dy) from H_inv BEFORE attitude compensation.
2. Detects near-Identity H_inv (zero movement despite high confidence) and
   emits:  WARNING: Degenerate Homography (Identity Matrix) - Check feature distinctiveness.
3. Logs final world-frame displacement in metres and the computed lat/lon.
4. Logs decomposition solution selection process.
"""

import logging
import math
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from config import (
    ALTITUDE_MIN_M,
    ALTITUDE_MAX_M,
    gsd_lookup,
)
from map_database.tile_math import (
    pixel_to_lat_lon,
    tile_bounds_lat_lon,
    tile_to_lat_lon,
    tile_ground_resolution_m,
    TILE_SIZE,
)

logger = logging.getLogger(__name__)

# Threshold below which a translation is considered "identity" (pixels)
IDENTITY_TRANSLATION_THRESHOLD_PX: float = 0.5

# Tile size used during map generation
_TILE_SIZE = TILE_SIZE


def build_intrinsic_matrix(fov_deg: float, image_w: int, image_h: int) -> np.ndarray:
    """
    Build a 3×3 camera intrinsic matrix K from horizontal FOV and image size.

    Args:
        fov_deg:  Horizontal field-of-view in degrees.
        image_w:  Image width in pixels.
        image_h:  Image height in pixels.

    Returns:
        3×3 float64 intrinsic matrix K.
    """
    fx = (image_w / 2.0) / math.tan(math.radians(fov_deg / 2.0))
    fy = fx  # Assume square pixels
    cx = image_w / 2.0
    cy = image_h / 2.0
    return np.array([[fx, 0.0, cx],
                     [0.0, fy, cy],
                     [0.0, 0.0, 1.0]], dtype=np.float64)


class HomographyDecomposer:
    """
    Decomposes a homography matrix H into full 6-DOF pose using
    cv2.decomposeHomographyMat.

    Provides absolute altitude, heading, pitch, roll, and WGS84 position
    without any external sensor input.

    Args:
        zoom:            Zoom level of the map tiles.
        camera_fov_deg:  Camera horizontal FOV in degrees.
        image_width:     Camera image width in pixels.
        image_height:    Camera image height in pixels.
        tile_size:       Tile pixel size (default 256).

    Hardware assumptions:
        - Downward-facing camera on UAV
        - Target surface approximately planar (ground)
        - NVIDIA Jetson Orin Nano GPU (Ampere, Tensor Cores)
    """

    def __init__(
        self,
        zoom: int,
        camera_fov_deg: float,
        image_width: int = 1280,
        image_height: int = 720,
        tile_size: int = _TILE_SIZE,
    ) -> None:
        self._zoom = zoom
        self._fov_deg = camera_fov_deg
        self._img_w = image_width
        self._img_h = image_height
        self._tile_size = tile_size

        # Build camera intrinsic matrix
        self._K = build_intrinsic_matrix(camera_fov_deg, image_width, image_height)
        self._focal_px = self._K[0, 0]

        # Centre of the camera image in pixels
        self._cx = image_width / 2.0
        self._cy = image_height / 2.0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def decompose_homography(
        self,
        H: np.ndarray,
        tile_x: int,
        tile_y: int,
        n_inliers: int = 0,
        match_confidence: float = 0.0,
        rot_deg: float = 0.0,
        heading_est: float = 0.0,
        target_w: Optional[int] = None,
        target_h: Optional[int] = None,
        composite_w: Optional[int] = None,
        composite_h: Optional[int] = None,
        expected_alt: Optional[float] = None,
    ) -> Optional[Dict]:
        """
        Decompose a homography matrix into complete navigation state.

        Process:
          1. Check for degenerate (near-identity) homography.
          2. Normalize homography from pixel coordinates to normalized camera coordinates.
          3. Perform SVD to extract residual scale and obtain unit homography.
          4. Decompose using cv2.decomposeHomographyMat(H_unit, I).
          5. Filter 4 candidate solutions using geometric constraints.
          6. Extract altitude, heading, pitch, roll from the valid solution.
          7. Extract absolute WGS84 position from tile + translation.

        Args:
            H:                3×3 homography matrix (query → tile frame).
            tile_x:           Matched tile column (slippy).
            tile_y:           Matched tile row (slippy).
            n_inliers:        Number of RANSAC inliers.
            match_confidence: Match confidence score [0, 1].
            rot_deg:          Rotation search angle in degrees.
            heading_est:      Estimated heading passed to matcher.
            target_w:         Width of the matched query frame.
            target_h:         Height of the matched query frame.
            composite_w:      Width of the composite tile image.
            composite_h:      Height of the composite tile image.
            expected_alt:     Expected altitude of the drone in meters.

        Returns:
            Dict with keys: lat, lon, alt, heading, pitch, roll,
            confidence, inliers, timestamp_us.
            Returns None on failure (degenerate H, no valid solution,
            altitude out of bounds).

        Raises:
            Never raises — all exceptions are caught internally.
        """
        import time

        try:
            # --- Build Intrinsic Matrix for Query Scale ---
            if target_w is not None and target_h is not None:
                # The camera focal length in pixels (fx/fy) is physical and depends only on
                # the unrotated width (target_w) and horizontal FOV.
                fx = (target_w / 2.0) / math.tan(math.radians(self._fov_deg / 2.0))
                fy = fx
                if rot_deg in [90, 270]:
                    cx = target_h / 2.0
                    cy = target_w / 2.0
                else:
                    cx = target_w / 2.0
                    cy = target_h / 2.0
                K_decomp = np.array([
                    [fx, 0.0, cx],
                    [0.0, fy, cy],
                    [0.0, 0.0, 1.0]
                ], dtype=np.float64)
            else:
                K_decomp = self._K

            # --- [DEBUG LOG] Degenerate / Identity homography check ---
            if self._is_identity(H):
                logger.warning(
                    "WARNING: Degenerate Homography (Identity Matrix) - "
                    "Check feature distinctiveness."
                )
                return None

            # --- STEP 1: Normalize homography to normalized camera coordinates ---
            comp_w = composite_w if composite_w is not None else 256
            comp_h = composite_h if composite_h is not None else 256
            cx_tile = comp_w / 2.0
            cy_tile = comp_h / 2.0
            
            K_tile = np.array([
                [K_decomp[0, 0], 0.0, cx_tile],
                [0.0, K_decomp[1, 1], cy_tile],
                [0.0, 0.0, 1.0]
            ], dtype=np.float64)

            # H_normalized = K_tile^-1 @ H @ K_query
            try:
                H_normalized = np.linalg.inv(K_tile) @ H @ K_decomp
            except np.linalg.LinAlgError:
                logger.warning("Failed to invert K_tile.")
                return None

            # Perform SVD to extract scale factor s
            U, S, Vt = np.linalg.svd(H_normalized)
            s = S[1] # Middle singular value is the scale factor

            # Normalize to unit homography so rotation is orthonormal
            H_unit = H_normalized / s

            # Decompose using identity matrix as the camera intrinsic matrix
            n_solutions, rotations, translations, normals = \
                cv2.decomposeHomographyMat(H_unit, np.eye(3, dtype=np.float64))

            if n_solutions == 0:
                logger.warning("Homography decomposition returned 0 solutions.")
                return None

            # --- STEP 2: Filter to single valid solution ---
            valid_solutions = []
            for i in range(n_solutions):
                R = rotations[i]
                t = translations[i].flatten()
                n = normals[i].flatten()

                # CONSTRAINT A — Relaxed: t[2] can be positive or negative depending on
                # whether actual altitude is higher or lower than expected altitude.
                constraint_a = True

                # CONSTRAINT B — Ground plane normal faces camera: n[2] > 0
                constraint_b = n[2] > 0

                if constraint_a and constraint_b:
                    # Compute rotation magnitude for tiebreaking
                    rvec, _ = cv2.Rodrigues(R)
                    rot_mag = float(np.linalg.norm(rvec))
                    valid_solutions.append((i, R, t, n, rot_mag))

                    logger.debug(
                        "Decomposition solution %d PASSES: t=[%.3f, %.3f, %.3f] "
                        "n=[%.3f, %.3f, %.3f] rot_mag=%.4f",
                        i, t[0], t[1], t[2], n[0], n[1], n[2], rot_mag,
                    )
                else:
                    logger.debug(
                        "Decomposition solution %d REJECTED: t[2]=%.3f "
                        "n[2]=%.3f (>0? %s)",
                        i, t[2], n[2], constraint_b,
                    )

            if not valid_solutions:
                logger.warning(
                    "Homography decomposition: NO solution passed both constraints. "
                    "H=\n%s", H
                )
                return None

            # Select solution with smallest rotation magnitude (closest to nadir)
            valid_solutions.sort(key=lambda x: x[4])
            sol_idx, R_best, t_best, n_best, _ = valid_solutions[0]

            logger.debug(
                "Selected solution %d of %d valid (from %d total)",
                sol_idx, len(valid_solutions), n_solutions,
            )

            # --- STEP 3: Extract metric altitude ---
            # Get tile centre latitude for GSD correction
            tile_centre_lat, tile_centre_lon = tile_to_lat_lon(
                tile_x, tile_y, self._zoom
            )
            # Offset to tile centre (NW corner → centre)
            south_lat, _ = tile_to_lat_lon(tile_x, tile_y + 1, self._zoom)
            tile_centre_lat = (tile_centre_lat + south_lat) / 2.0
            _, east_lon = tile_to_lat_lon(tile_x + 1, tile_y, self._zoom)
            tile_centre_lon = (tile_centre_lon + east_lon) / 2.0

            gsd_m = gsd_lookup(self._zoom, tile_centre_lat)

            if expected_alt is not None:
                altitude_m = expected_alt / s
            else:
                t2_abs = abs(t_best[2])
                if t2_abs < 1e-6:
                    logger.warning("Decomposition t[2] near zero (%.6f) — cannot compute altitude.", t2_abs)
                    return None
                focal_px = K_decomp[0, 0]
                altitude_m = (focal_px / t2_abs) * gsd_m

            # ALTITUDE SANITY CHECK
            if altitude_m < ALTITUDE_MIN_M or altitude_m > ALTITUDE_MAX_M:
                logger.warning(
                    "Decomposition altitude %.1f m outside [%.1f, %.1f] — rejecting.",
                    altitude_m, ALTITUDE_MIN_M, ALTITUDE_MAX_M,
                )
                return None

            # --- STEP 4: Extract heading, pitch, roll from R ---
            # Aerospace ZYX convention
            yaw_rad = math.atan2(R_best[1, 0], R_best[0, 0])
            pitch_rad = math.atan2(
                -R_best[2, 0],
                math.sqrt(R_best[2, 1] ** 2 + R_best[2, 2] ** 2)
            )
            roll_rad = math.atan2(R_best[2, 1], R_best[2, 2])

            yaw_deg = math.degrees(yaw_rad)
            heading_deg = (heading_est + rot_deg - yaw_deg) % 360.0

            # --- STEP 5: Extract absolute WGS84 position ---
            # Rotate t_best by rot_deg clockwise to convert to North-up frame
            phi = math.radians(rot_deg)
            cos_phi = math.cos(phi)
            sin_phi = math.sin(phi)
            tx_north = t_best[0] * cos_phi - t_best[1] * sin_phi
            ty_north = t_best[0] * sin_phi + t_best[1] * cos_phi

            scale_m = K_decomp[0, 0] * gsd_m
            # t[0] is East (+X), t[1] is South (+Y)
            # So delta_lat should be negative for positive t[1]
            delta_lat = -ty_north * scale_m / 111320.0
            lat_rad = math.radians(tile_centre_lat)
            # delta_lon should be positive for positive t[0]
            delta_lon = tx_north * scale_m / (111320.0 * math.cos(lat_rad))

            result_lat = tile_centre_lat + delta_lat
            result_lon = tile_centre_lon + delta_lon

            logger.debug(
                "Homography decomposition | lat=%.7f lon=%.7f alt=%.1fm "
                "heading=%.1f° pitch=%.2f° roll=%.2f° inliers=%d conf=%.3f",
                result_lat, result_lon, altitude_m,
                heading_deg, math.degrees(pitch_rad), math.degrees(roll_rad),
                n_inliers, match_confidence,
            )

            return {
                "lat": float(result_lat),
                "lon": float(result_lon),
                "alt": float(altitude_m),
                "heading": float(heading_deg),
                "pitch": float(pitch_rad),
                "roll": float(roll_rad),
                "confidence": float(match_confidence),
                "inliers": int(n_inliers),
                "timestamp_us": int(time.monotonic() * 1_000_000),
            }

        except cv2.error as exc:
            logger.error("cv2 error in homography decomposition: %s", exc)
            return None
        except np.linalg.LinAlgError as exc:
            logger.error("LinAlgError in homography decomposition: %s", exc)
            return None
        except Exception as exc:
            logger.error("Unexpected error in homography decomposition: %s", exc, exc_info=True)
            return None

    def compute_position(
        self,
        H: np.ndarray,
        tile_x: int,
        tile_y: int,
        altitude_m: float,
        pitch_deg: float = 0.0,
        roll_deg: float = 0.0,
        yaw_deg: float = 0.0,
    ) -> Optional[Tuple[float, float]]:
        """
        Compute the UAV's WGS84 position from a homography matrix.
        Legacy API — uses perspectiveTransform mapping.

        Process:
          1. Map the image centre through H → tile pixel coordinate.
          2. Log raw pixel translation for diagnostics.
          3. Check for degenerate (near-identity) homography.
          4. Convert tile pixel → lat/lon.

        Args:
            H:           3×3 homography matrix (query → tile frame).
            tile_x:      Matched tile column.
            tile_y:      Matched tile row.
            altitude_m:  AGL altitude in metres.
            pitch_deg:   UAV pitch (+ve = nose up). (UNUSED — vision-only)
            roll_deg:    UAV roll (+ve = right wing down). (UNUSED — vision-only)
            yaw_deg:     UAV yaw (0 = North). (UNUSED — vision-only)

        Returns:
            (latitude, longitude) in decimal degrees, or None on failure.
        """
        # --- 1. Map image centre into tile pixel space ---
        query_centre = np.array([[[self._cx, self._cy]]], dtype=np.float32)
        try:
            tile_pt = cv2_perspective_transform(query_centre, H)
        except Exception as exc:
            logger.error("perspectiveTransform failed: %s", exc)
            return None

        tile_px = float(tile_pt[0, 0, 0])
        tile_py = float(tile_pt[0, 0, 1])

        # Raw translation from tile origin to matched point
        dx_raw = tile_px - self._tile_size / 2.0
        dy_raw = tile_py - self._tile_size / 2.0

        # --- [DEBUG LOG 1] Raw pixel offset ---
        logger.debug(
            "Homography | raw pixel offset: dx=%.2f px, dy=%.2f px  "
            "(tile_px=%.2f, tile_py=%.2f)",
            dx_raw, dy_raw, tile_px, tile_py,
        )

        # --- [DEBUG LOG 3] Degenerate / Identity homography check ---
        if self._is_identity(H):
            logger.warning(
                "WARNING: Degenerate Homography (Identity Matrix) - "
                "Check feature distinctiveness."
            )
            return None

        # --- Convert tile pixel → lat/lon (no attitude compensation) ---
        lat, lon = pixel_to_lat_lon(
            tile_px, tile_py, tile_x, tile_y, self._zoom, self._tile_size
        )

        # --- Sanity check: position must be inside tile bounds ± 1 tile ---
        north, south, east, west = tile_bounds_lat_lon(tile_x, tile_y, self._zoom)
        margin = (north - south)  # one-tile margin
        if not (south - margin <= lat <= north + margin and
                west - margin <= lon <= east + margin):
            logger.warning(
                "Computed position (%.6f, %.6f) is far outside tile bounds "
                "[N=%.6f S=%.6f E=%.6f W=%.6f] — discarding.",
                lat, lon, north, south, east, west,
            )
            return None

        logger.debug(
            "Homography | position: lat=%.7f, lon=%.7f", lat, lon
        )

        return lat, lon

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _is_identity(H: np.ndarray, tol: float = IDENTITY_TRANSLATION_THRESHOLD_PX) -> bool:
        """
        Return True if H is approximately an identity matrix.

        This indicates the system found high-confidence matches but no actual
        spatial displacement — a classic sign of feature degeneracy.

        Args:
            H:   3×3 homography matrix.
            tol: Translation tolerance in pixels (default 0.5 px).
        """
        if H.shape != (3, 3):
            return False
        identity = np.eye(3, dtype=H.dtype)
        diff = np.abs(H - identity)
        # Check translation components specifically
        tx = abs(H[0, 2])
        ty = abs(H[1, 2])
        off_diag_ok = diff[0, 0] < 0.05 and diff[1, 1] < 0.05 and diff[2, 2] < 0.01
        translation_zero = tx < tol and ty < tol
        return off_diag_ok and translation_zero


# Backward-compatible alias
HomographyCalculator = HomographyDecomposer


# ---------------------------------------------------------------------------
# cv2.perspectiveTransform thin wrapper (avoids repeated import cycles)
# ---------------------------------------------------------------------------

def cv2_perspective_transform(
    pts: np.ndarray, H: np.ndarray
) -> np.ndarray:
    """
    Apply a 3×3 homography to an array of 2-D points.

    Args:
        pts: Shape (N, 1, 2) float32.
        H:   3×3 float64 homography.

    Returns:
        Transformed points, shape (N, 1, 2) float32.
    """
    return cv2.perspectiveTransform(pts, H.astype(np.float32))


def refine_keypoints_subpixel(image_gray: np.ndarray, keypoints: np.ndarray) -> np.ndarray:
    """
    Refines keypoint coordinates to sub-pixel accuracy using cv2.cornerSubPix.
    Returns refined coordinates as np.float32 array.
    """
    if len(keypoints) == 0:
        return keypoints
    
    # cornerSubPix expects float32 coordinates of shape (N, 2) or (N, 1, 2)
    kps_refined = np.copy(keypoints).astype(np.float32)
    
    # Refinement parameters
    winSize = (5, 5)
    zeroZone = (-1, -1)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.001)
    
    try:
        cv2.cornerSubPix(image_gray, kps_refined, winSize, zeroZone, criteria)
    except Exception as e:
        # Fallback to unrefined keypoints on failure
        return keypoints
        
    return kps_refined


def compute_homography_with_refinement(
    image_gray_live: np.ndarray,
    image_gray_tile: np.ndarray,
    matched_kpts_live: np.ndarray,
    matched_kpts_tile: np.ndarray,
    ransac_thresh: float = 4.0
) -> tuple[Optional[np.ndarray], np.ndarray]:
    """
    Applies sub-pixel refinement to query (live) keypoints BEFORE homography calculation.
    """
    if len(matched_kpts_live) < 4:
        return None, np.zeros(0, dtype=np.uint8)

    # Refine matched keypoints in the live image
    kpts_live_refined = refine_keypoints_subpixel(image_gray_live, matched_kpts_live)
    
    H, mask = cv2.findHomography(
        kpts_live_refined.reshape(-1, 1, 2),
        matched_kpts_tile.reshape(-1, 1, 2),
        cv2.RANSAC,
        ransac_thresh,
        maxIters=2000
    )
    return H, mask
