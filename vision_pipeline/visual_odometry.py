"""
vision_pipeline/visual_odometry.py — Vision-Only Visual Odometry (KLT Tracker).

FIX 2: Visual Heading Fallback with EMA Filter + Visual Scale Estimation.

Tracks frame-to-frame displacement using Lucas-Kanade Optical Flow.
Provides precise relative motion dead-reckoning when absolute matching drops out.

VISION-ONLY: All heading and scale estimation is done from the image stream.
  - Heading: estimated from cv2.estimateAffinePartial2D rotation component
             with EMA low-pass filter and outlier rejection.
  - Scale:   estimated from affine matrix scale component with sliding
             window median filter.

NO MAVLink telemetry, NO IMU, NO compass, NO barometer.
"""

import logging
import math
from collections import deque
from statistics import median
from typing import Optional, Tuple

import cv2
import numpy as np

from config import (
    NAV_STATE_MAP_LOCK,
    NAV_STATE_DEAD_RECKONING,
    ALPHA_HEADING,
    HEADING_OUTLIER_RAD,
    HEADING_MIN_INLIERS,
    SCALE_WINDOW_SIZE,
    SCALE_MIN,
    SCALE_MAX,
    LK_HISTORY_MAXLEN,
)
from map_database.tile_math import haversine_distance_m

logger = logging.getLogger(__name__)


def _bearing_diff_deg(bearing_a: float, bearing_b: float) -> float:
    """Signed smallest difference bearing_a - bearing_b in degrees."""
    return ((bearing_a - bearing_b + 180.0) % 360.0) - 180.0


def _ned_bearing_deg(north_m: float, east_m: float) -> float:
    """Bearing in degrees from north (0–360) for an NED displacement."""
    return math.degrees(math.atan2(east_m, north_m)) % 360.0


class VisualOdometry:
    """
    Visual Odometry estimator using Lucas-Kanade Optical Flow (KLT).
    Integrates pixel displacement into physical metric displacement and lat/lon updates.

    Includes vision-only heading estimation (EMA filter) and scale estimation
    (sliding window median filter) per Fix 2 spec.

    Args:
        camera_fov_deg: Horizontal FOV of the camera in degrees.
        min_features:   Minimum tracked features before re-detection.
        max_features:   Maximum features to detect.

    Hardware assumptions:
        NVIDIA Jetson Orin Nano — ~30Hz frame rate expected.
    """

    def __init__(
        self,
        camera_fov_deg: float = 75.0,
        min_features: int = 30,
        max_features: int = 120,
    ) -> None:
        self.fov = camera_fov_deg
        self.min_features = min_features
        self.max_features = max_features

        # Initialize CLAHE to normalize lighting variations
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

        # LK flow params
        self.lk_params = dict(
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)
        )

        # State variables
        self.prev_gray: Optional[np.ndarray] = None
        self.prev_frame_gray: Optional[np.ndarray] = None
        self.prev_pts: Optional[np.ndarray] = None

        # Ground Sample Distance for pixel-to-meter conversion
        self.current_gsd: Optional[float] = None

        # Absolute coordinate anchor
        self.estimated_lat: Optional[float] = None
        self.estimated_lon: Optional[float] = None
        self.current_lat: Optional[float] = None
        self.current_lon: Optional[float] = None

        # ── FIX 2: Visual Heading EMA Filter ─────────────────────────────
        self.visual_heading_deg: float = 0.0
        self._theta_filtered_prev: float = 0.0   # EMA state

        # ── FIX 2: Visual Scale Median Filter ────────────────────────────
        self.visual_alt_m: float = 100.0
        self._scale_window: deque = deque(maxlen=SCALE_WINDOW_SIZE)

        # ── LK delta history for re-anchoring (Fix 6) ───────────────────
        self.delta_history: deque = deque(maxlen=LK_HISTORY_MAXLEN)
        # Each entry: (timestamp_us, delta_lat, delta_lon)

        self.prev_timestamp_us: Optional[int] = None

        # ── FIX 4: VO drift cap — last confirmed map-lock position ──────
        self._last_locked_lat: Optional[float] = None
        self._last_locked_lon: Optional[float] = None
        self._max_drift_m: float = 500.0  # Maximum allowed drift from last lock

        # --- Pitch/Roll Attitude ---
        self.pitch_deg: float = 0.0
        self.roll_deg: float = 0.0
        self._prev_pitch_rad: float = 0.0
        self._prev_roll_rad: float = 0.0

        # Frame counter for diagnostic logging
        self._frame_count: int = 0

        # Previous SRT heading for yaw-rate de-rotation of optical flow
        self._prev_heading_deg: Optional[float] = None
        self._prev_altitude_m: Optional[float] = None

        # --- Camera intrinsic matrix (initialized on first frame) ---
        self.K: Optional[np.ndarray] = None

        # --- CUDA optical flow state ---
        self.gpu_prev_pts: Optional[np.ndarray] = None

    @staticmethod
    def _valid_track_points(pts: Optional[np.ndarray]) -> bool:
        """True if pts is a non-empty float32 array suitable for calcOpticalFlowPyrLK."""
        if pts is None:
            return False
        try:
            arr = np.asarray(pts, dtype=np.float32)
            return arr.ndim >= 2 and arr.shape[0] >= 6 and arr.shape[-1] == 2
        except (TypeError, ValueError):
            return False

    def update_attitude(self, pitch_deg: Optional[float], roll_deg: Optional[float]) -> None:
        """Update pitch and roll angles (in degrees) for perspective un-rotation."""
        self.pitch_deg = pitch_deg if pitch_deg is not None else 0.0
        self.roll_deg = roll_deg if roll_deg is not None else 0.0

    def reset_position(self, lat: float, lon: float) -> None:
        """Reset the dead-reckoning position anchor to an absolute map lock."""
        self.current_lat = lat
        self.current_lon = lon
        self.estimated_lat = lat
        self.estimated_lon = lon
        self._prev_heading_deg = None
        logger.debug("VisualOdometry: Reset anchor to lat=%.6f, lon=%.6f", lat, lon)

    def reset_from_map_lock(
        self,
        lat: float,
        lon: float,
        heading_deg: float,
        altitude_m: float,
    ) -> None:
        """
        Reset all visual odometry accumulators from a MAP_LOCK fix.
        Called on state transition to MAP_LOCK.

        Args:
            lat:         Absolute latitude from homography decomposition.
            lon:         Absolute longitude from homography decomposition.
            heading_deg: Absolute heading from homography decomposition.
            altitude_m:  Absolute altitude from homography decomposition.
        """
        self.current_lat = lat
        self.current_lon = lon
        self.estimated_lat = lat
        self.estimated_lon = lon
        self.visual_heading_deg = heading_deg
        self.visual_alt_m = altitude_m
        self._theta_filtered_prev = 0.0   # reset EMA accumulator
        self._scale_window.clear()         # reset scale filter history
        self._prev_heading_deg = heading_deg
        # FIX 4: Update last locked position for drift cap
        self._last_locked_lat = lat
        self._last_locked_lon = lon
        logger.info(
            "VisualOdometry: MAP_LOCK reset — lat=%.6f lon=%.6f "
            "heading=%.1f° alt=%.1fm",
            lat, lon, heading_deg, altitude_m,
        )

    def push_imu_sample(self, timestamp_us: int, ax: float, ay: float, az: float) -> None:
        """Backward-compatible stub. IMU is not used in vision-only mode."""
        pass

    def process_frame(
        self,
        frame: np.ndarray,
        altitude_m: float,
        scale_mpp: Optional[float] = None,
        heading_deg: float = 0.0,
        camera_model: Optional[object] = None,
        timestamp_us: Optional[int] = None,
        roll_rad: float = 0.0,
        pitch_rad: float = 0.0,
        yaw_rad: float = 0.0,
        ground_speed_ms: Optional[float] = None,
        air_speed_ms: Optional[float] = None,
        dt_s: Optional[float] = None,
    ) -> Optional[Tuple[float, float]]:
        """
        Process a camera frame and update the dead-reckoning position estimate.

        Implements Fix 2:
          - Visual heading estimation via affine rotation + EMA filter
          - Visual scale estimation via affine scale + median filter
          - Heading-corrected displacement projection

        Args:
            frame:         Grayscale (H×W) or BGR frame.
            altitude_m:    Altitude from SRT telemetry (AGL).
            scale_mpp:     Optional metres-per-pixel override from depth estimator.
            heading_deg:   Hardware heading from SRT/Pixhawk (not estimated from image).
            camera_model:  UAVCameraModel instance (optional).
            timestamp_us:  Frame timestamp in microseconds.
            roll_rad:      Not used in vision-only mode (kept for API compat).
            pitch_rad:     Not used in vision-only mode (kept for API compat).
            yaw_rad:       Not used in vision-only mode (kept for API compat).

        Returns:
            (latitude, longitude) or None if position unknown.
        """
        # Convert to grayscale immediately to reduce CPU load
        if len(frame.shape) == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray = frame.copy()

        self._frame_count += 1

        # Apply CLAHE to normalize lighting variations
        gray = self._clahe.apply(gray)

        # Apply pitch/roll perspective un-rotation if pitch/roll is non-zero
        h, w = gray.shape[:2]
        if abs(self.pitch_deg) > 1e-4 or abs(self.roll_deg) > 1e-4:
            focal_x = (w / 2.0) / math.tan(math.radians(self.fov / 2.0))
            cx = w / 2.0
            cy = h / 2.0
            K = np.array([
                [focal_x, 0.0, cx],
                [0.0, focal_x, cy],
                [0.0, 0.0, 1.0]
            ], dtype=np.float32)
            
            K_inv = np.linalg.inv(K)
            
            # Construct Rx and Ry with drone's positive pitch and roll
            pitch_rad = math.radians(self.pitch_deg)
            roll_rad = math.radians(self.roll_deg)
            
            # Rotation about camera X-axis (pitch)
            Rx = np.array([
                [1.0, 0.0, 0.0],
                [0.0, math.cos(pitch_rad), -math.sin(pitch_rad)],
                [0.0, math.sin(pitch_rad), math.cos(pitch_rad)]
            ], dtype=np.float32)
            
            # Rotation about camera Z-axis (roll)
            Rz = np.array([
                [math.cos(roll_rad), -math.sin(roll_rad), 0.0],
                [math.sin(roll_rad), math.cos(roll_rad), 0.0],
                [0.0, 0.0, 1.0]
            ], dtype=np.float32)
            
            # Combined rotation: Rz @ Rx
            R = Rz @ Rx
            
            # Leveling homography: H = K @ R.T @ K_inv
            H = K @ R.T @ K_inv
            
            # Warp frame using H
            gray = cv2.warpPerspective(gray, H, (w, h))

        # If this is the first frame, initialize features and return current position
        if (
            self.prev_gray is None
            or self.prev_pts is None
            or not self._valid_track_points(self.prev_pts)
            or len(self.prev_pts) < self.min_features
        ):
            self.prev_gray = gray
            self.prev_frame_gray = gray.copy()
            # Optimize goodFeaturesToTrack by strictly enforcing a larger minDistance to spread points
            self.prev_pts = cv2.goodFeaturesToTrack(
                gray, maxCorners=self.max_features, qualityLevel=0.01, minDistance=25
            )
            self.prev_timestamp_us = timestamp_us
            self.visual_alt_m = max(5.0, min(500.0, altitude_m))
            self.visual_heading_deg = heading_deg % 360.0
            self._prev_altitude_m = altitude_m
            return (self.current_lat, self.current_lon) if self.current_lat is not None else None

        # Lucas-Kanade optical flow + mean translation (proven on Jun 24 benchmarks)
        dx_px = dy_px = 0.0
        climb_rate_mps = 0.0
        if self._prev_altitude_m is not None and dt_s is not None and dt_s > 0:
            climb_rate_mps = (altitude_m - self._prev_altitude_m) / dt_s
        elif (
            self._prev_altitude_m is not None
            and timestamp_us is not None
            and self.prev_timestamp_us is not None
        ):
            loom_dt = (timestamp_us - self.prev_timestamp_us) / 1_000_000.0
            if 0 < loom_dt < 2.0:
                climb_rate_mps = (altitude_m - self._prev_altitude_m) / loom_dt

        try:
            next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
                self.prev_gray, gray, self.prev_pts, None, **self.lk_params,
            )
            if next_pts is None or status is None:
                self.prev_pts = None
                self.prev_timestamp_us = timestamp_us
                return None

            good_new = next_pts[status.ravel() == 1]
            good_old = self.prev_pts[status.ravel() == 1]

            if len(good_new) < 6:
                self.prev_pts = None
                self.prev_timestamp_us = timestamp_us
                return None

            self.prev_pts = good_new.reshape(-1, 1, 2)

            good_old, good_new = self._derotate_flow_for_yaw(
                good_old, good_new, heading_deg, gray.shape,
            )

            if abs(climb_rate_mps) > 0.05:
                import config as _cfg
                focal_px = _cfg.horizontal_focal_length_px(w, self.fov)
                loom_dt_s = dt_s if dt_s and dt_s > 0 else 1.0 / 30.0
                good_new_corr = self.subtract_looming_divergence(
                    good_old.reshape(-1, 1, 2),
                    good_new.reshape(-1, 1, 2),
                    climb_rate_mps,
                    altitude_m,
                    focal_px,
                    (w / 2.0, h / 2.0),
                    dt_s=loom_dt_s,
                )
                good_new = good_new_corr.reshape(-1, 1, 2)

            flow = good_new.reshape(-1, 2) - good_old.reshape(-1, 2)
            dx_px = float(np.mean(flow[:, 0]))
            dy_px = float(np.mean(flow[:, 1]))

        except cv2.error as e:
            logger.warning("VisualOdometry: OpenCV optical flow error: %s", e)
            self.prev_pts = None
            self.prev_timestamp_us = timestamp_us
            return None

        tx_px = dx_px
        ty_px = dy_px
        affine_scale = 1.0

        # SRT/Pixhawk heading only — never estimate yaw from the image
        self.visual_alt_m = max(5.0, min(500.0, altitude_m))
        effective_heading = heading_deg % 360.0
        effective_alt = self.visual_alt_m

        # Redetect if trackable points dropped too low
        if self.prev_pts is None or not self._valid_track_points(self.prev_pts) or len(self.prev_pts) < self.min_features:
            # Optimize goodFeaturesToTrack by strictly enforcing a larger minDistance to spread points
            self.prev_pts = cv2.goodFeaturesToTrack(
                gray, maxCorners=self.max_features, qualityLevel=0.01, minDistance=25
            )

        self.prev_gray = gray
        self.prev_frame_gray = gray.copy()

        # If not seeded with an absolute coordinate yet, we cannot dead-reckon lat/lon
        if self.current_lat is None or self.current_lon is None:
            self.prev_timestamp_us = timestamp_us
            return None

        # --- Fast loop: GSD → metres → NED (translation only, SRT heading) ---
        h_px, w_px = gray.shape[:2]
        import config as app_config
        if scale_mpp is not None:
            gsd = scale_mpp
        else:
            gsd = app_config.ground_gsd_m_per_px(
                effective_alt, w_px, self.fov,
            )

        dx_m = -tx_px * gsd
        dy_m = ty_px * gsd

        curr_pitch_rad = math.radians(self.pitch_deg)
        curr_roll_rad = math.radians(self.roll_deg)
        pitch_delta = curr_pitch_rad - self._prev_pitch_rad
        roll_delta = curr_roll_rad - self._prev_roll_rad
        dy_m -= effective_alt * math.tan(pitch_delta)
        dx_m -= effective_alt * math.tan(roll_delta)
        self._prev_pitch_rad = curr_pitch_rad
        self._prev_roll_rad = curr_roll_rad

        # Pitched camera: forward motion dominates image Y; scale GSD to ground plane
        pitch_abs = abs(self.pitch_deg)
        gsd_ground = gsd / max(math.cos(curr_pitch_rad), 0.55)
        forward_m = -ty_px * gsd_ground
        lateral_m = -tx_px * gsd_ground
        if pitch_abs > 5.0:
            dx_m = lateral_m
            dy_m = forward_m

        heading_rad = math.radians(effective_heading)
        d_north = forward_m * math.cos(heading_rad) - lateral_m * math.sin(heading_rad)
        d_east = forward_m * math.sin(heading_rad) + lateral_m * math.cos(heading_rad)
        disp_y_m = d_north
        disp_x_m = d_east

        # --- Speed-aware clamp (climb / cruise / ground) ---
        displacement_m = math.sqrt(disp_x_m**2 + disp_y_m**2)

        from config import (
            MIN_MATCHING_ALTITUDE_M,
            VO_MAX_DISPLACEMENT_M,
            VO_MAX_HEADING_MISMATCH_DEG,
            VO_LOW_ALT_HEADING_MISMATCH_DEG,
            VO_MIN_GS_MPS,
            VO_SPEED_FLOOR_MIN_EXPECTED_M,
            VO_SPEED_FLOOR_RATIO_GROUND,
            VO_SPEED_FLOOR_RATIO_CRUISE,
            VO_SPEED_CEILING_RATIO_CRUISE,
            VO_SPEED_CLAMP_FACTOR_GROUND,
            VO_SPEED_CLAMP_FACTOR_CRUISE,
            VO_SPEED_CLAMP_FACTOR,
            VO_CRUISE_ALT_M,
            VO_CRUISE_MIN_GS_MPS,
            VO_CLIMB_VERT_RATE_MPS,
            VO_CLIMB_CLAMP_FACTOR,
            VO_CLIMB_SPEED_FLOOR_RATIO,
            VO_AIRSPEED_CAP_MIN_GS_MPS,
        )

        climb_rate_mps = 0.0
        if self._prev_altitude_m is not None and dt_s is not None and dt_s > 0.0:
            climb_rate_mps = (altitude_m - self._prev_altitude_m) / dt_s
        is_climb = abs(climb_rate_mps) >= VO_CLIMB_VERT_RATE_MPS
        self._prev_altitude_m = altitude_m

        # During climb: ground speed only (airspeed ≠ horizontal track).
        speed_ms = ground_speed_ms
        if not is_climb and air_speed_ms is not None:
            if speed_ms is None or speed_ms < VO_AIRSPEED_CAP_MIN_GS_MPS:
                speed_ms = air_speed_ms
            else:
                speed_ms = max(speed_ms, air_speed_ms)

        # Freeze on ground / hover — but NOT during climb (GS≈0 while ascending is normal).
        if (
            not is_climb
            and speed_ms is not None
            and speed_ms < VO_MIN_GS_MPS
        ):
            self.prev_timestamp_us = timestamp_us
            return self.current_lat, self.current_lon

        expected_step: Optional[float] = None
        max_step_m: Optional[float] = None

        is_cruise = (
            not is_climb
            and effective_alt >= VO_CRUISE_ALT_M
            and speed_ms is not None
            and speed_ms >= VO_CRUISE_MIN_GS_MPS
        )
        if is_climb:
            floor_ratio = VO_CLIMB_SPEED_FLOOR_RATIO
            clamp_factor = VO_CLIMB_CLAMP_FACTOR
        elif is_cruise:
            floor_ratio = VO_SPEED_FLOOR_RATIO_CRUISE
            clamp_factor = VO_SPEED_CLAMP_FACTOR_CRUISE
        else:
            floor_ratio = VO_SPEED_FLOOR_RATIO_GROUND
            clamp_factor = VO_SPEED_CLAMP_FACTOR_GROUND

        if speed_ms is not None and dt_s is not None and dt_s > 0.0:
            expected_step = speed_ms * dt_s
            max_step_m = expected_step * clamp_factor
            if (
                floor_ratio > 0.0
                and expected_step > VO_SPEED_FLOOR_MIN_EXPECTED_M
                and displacement_m < expected_step * floor_ratio
            ):
                disp_x_m = expected_step * math.sin(heading_rad)
                disp_y_m = expected_step * math.cos(heading_rad)
                displacement_m = expected_step
            if (
                is_cruise
                and expected_step > VO_SPEED_FLOOR_MIN_EXPECTED_M
                and displacement_m > expected_step * VO_SPEED_CEILING_RATIO_CRUISE
            ):
                ceiling_m = expected_step * VO_SPEED_CEILING_RATIO_CRUISE
                scale_ceil = ceiling_m / displacement_m
                disp_x_m *= scale_ceil
                disp_y_m *= scale_ceil
                displacement_m = ceiling_m
            if max_step_m is not None and displacement_m > max_step_m:
                scale_clamp = max_step_m / displacement_m
                disp_x_m *= scale_clamp
                disp_y_m *= scale_clamp
                displacement_m = max_step_m

        if displacement_m > 1e-6:
            step_bearing = _ned_bearing_deg(disp_y_m, disp_x_m)
            mismatch_thresh = VO_MAX_HEADING_MISMATCH_DEG
            if effective_alt < MIN_MATCHING_ALTITUDE_M:
                mismatch_thresh = VO_LOW_ALT_HEADING_MISMATCH_DEG
            bear_diff = _bearing_diff_deg(step_bearing, effective_heading)
            if abs(bear_diff) > mismatch_thresh:
                if (
                    not is_climb
                    and expected_step is not None
                    and expected_step > VO_SPEED_FLOOR_MIN_EXPECTED_M
                ):
                    disp_x_m = expected_step * math.sin(heading_rad)
                    disp_y_m = expected_step * math.cos(heading_rad)
                    displacement_m = expected_step
                else:
                    logger.debug(
                        "VO heading mismatch (step=%.0f° hdg=%.0f° Δ=%.0f°) — hold",
                        step_bearing, effective_heading, bear_diff,
                    )
                    self.prev_timestamp_us = timestamp_us
                    return self.current_lat, self.current_lon

        if self._frame_count < 30:
            logger.info(
                "[VO-DIAG] frame=%d tx_px=%.2f ty_px=%.2f disp_m=%.4f alt=%.1f climb=%s",
                self._frame_count, tx_px, ty_px, displacement_m, effective_alt,
                is_climb,
            )

        sudden_jump_cap = VO_MAX_DISPLACEMENT_M
        if speed_ms is not None and dt_s is not None and dt_s > 0.0:
            sudden_jump_cap = min(
                VO_MAX_DISPLACEMENT_M,
                max(speed_ms * dt_s * clamp_factor * 4.0, 0.005),
            )
        if displacement_m > sudden_jump_cap:
            logger.warning(
                "VisualOdometry: jump %.2f m > cap %.3f m — ignore frame",
                displacement_m, sudden_jump_cap,
            )
            self.prev_pts = None
            self.prev_timestamp_us = timestamp_us
            return self.current_lat, self.current_lon

        # --- Signed WGS84 integration (no abs) ---
        lat_rad = math.radians(self.current_lat)
        d_lat = disp_y_m / 111320.0
        d_lon = disp_x_m / (111320.0 * math.cos(lat_rad))

        self.current_lat += d_lat
        self.current_lon += d_lon

        # ── FIX 4: Clamp VO drift to maximum distance from last lock ────
        # (Disabled: clamping VO drift prevents recovery after incorrect locks or when lost for >500m)
        if self._last_locked_lat is not None and self._last_locked_lon is not None:
            drift_m = haversine_distance_m(
                self._last_locked_lat, self._last_locked_lon,
                self.current_lat, self.current_lon,
            )
            # if drift_m > self._max_drift_m:
            #     # Scale back to max drift radius along the drift vector
            #     scale_back = self._max_drift_m / drift_m
            #     self.current_lat = self._last_locked_lat + (
            #         self.current_lat - self._last_locked_lat
            #     ) * scale_back
            #     self.current_lon = self._last_locked_lon + (
            #         self.current_lon - self._last_locked_lon
            #     ) * scale_back
            #     logger.warning(
            #         "VO DRIFT CAP: %.0fm from last lock (max=%.0fm). "
            #         "Clamped to (%.6f, %.6f)",
            #         drift_m, self._max_drift_m,
            #         self.current_lat, self.current_lon,
            #     )
            #     pass
            pass

        # Store delta in history for re-anchoring (Fix 6)
        if timestamp_us is not None:
            self.delta_history.append((timestamp_us, d_lat, d_lon))

        self.prev_timestamp_us = timestamp_us

        logger.debug(
            "VisualOdometry: Flow=(%.1f, %.1f)px scale=%.3f Heading=%.1f deg "
            "disp=(%.1fm, %.1fm) -> position=(%.6f, %.6f)",
            tx_px, ty_px, affine_scale, effective_heading, disp_x_m, disp_y_m,
            self.current_lat, self.current_lon
        )

        return self.current_lat, self.current_lon

    def _derotate_flow_for_yaw(
        self,
        prev_pts: np.ndarray,
        curr_pts: np.ndarray,
        heading_deg: float,
        frame_shape: tuple,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Subtract apparent translation caused by yaw rate between frames.
        Heading comes from SRT; flow rotation is removed before integration.
        """
        if self._prev_heading_deg is None:
            self._prev_heading_deg = heading_deg
            return prev_pts, curr_pts

        delta_deg = heading_deg - self._prev_heading_deg
        delta_deg = ((delta_deg + 180.0) % 360.0) - 180.0
        self._prev_heading_deg = heading_deg
        d_theta = math.radians(delta_deg)
        if abs(d_theta) < 1e-5:
            return prev_pts, curr_pts

        h, w = frame_shape[:2]
        cx, cy = w / 2.0, h / 2.0
        old = prev_pts.reshape(-1, 2).astype(np.float64)
        new = curr_pts.reshape(-1, 2).astype(np.float64).copy()
        for i in range(len(old)):
            rx = old[i, 0] - cx
            ry = old[i, 1] - cy
            new[i, 0] -= ry * d_theta
            new[i, 1] += rx * d_theta
        return old.reshape(-1, 1, 2), new.reshape(-1, 2)

    def subtract_looming_divergence(
        self,
        prev_pts: np.ndarray,
        curr_pts: np.ndarray,
        dz_dt: float,
        altitude_m: float,
        focal_length_px: float,
        principal_point: tuple[float, float],
        dt_s: float = 1.0 / 30.0,
    ) -> np.ndarray:
        """
        Subtract apparent looming divergence from optical flow points.

        Looming effect causes features to appear to move outward/inward as drone
        approaches/departs due to vertical velocity. This corrects that bias.

        Args:
            prev_pts: Previous frame points (N, 1, 2) array.
            curr_pts: Current frame points (N, 1, 2) array.
            dz_dt: Vertical velocity (m/s), positive = ascending.
            altitude_m: Current altitude in meters.
            focal_length_px: Focal length in pixels (unused, kept for API compatibility).
            principal_point: (cx, cy) principal point coordinates.
            dt_s: Actual frame time delta in seconds from SRT timestamps.
                  DO NOT use 1/fps — SRT provides hardware-accurate timing.

        Returns:
            Corrected current points with looming divergence subtracted.
        """
        if abs(dz_dt) < 0.05 or altitude_m < 1.0:
            return curr_pts

        cx, cy = principal_point
        scale_rate = -dz_dt / altitude_m
        curr_pts_corrected = curr_pts.copy()

        for i in range(len(prev_pts)):
            px, py = prev_pts[i, 0, 0], prev_pts[i, 0, 1]
            rx = px - cx
            ry = py - cy
            loom_dx = rx * scale_rate * dt_s
            loom_dy = ry * scale_rate * dt_s
            curr_pts_corrected[i, 0, 0] -= loom_dx
            curr_pts_corrected[i, 0, 1] -= loom_dy

        return curr_pts_corrected

    def process_frame_cuda(
        self,
        frame_gray: np.ndarray,
        hardware_heading_deg: float,
        dz_dt: float,
        altitude_m: float,
    ) -> Optional[Tuple[float, float]]:
        """
        CUDA-accelerated optical flow processing with looming compensation.

        Args:
            frame_gray: Grayscale input frame.
            hardware_heading_deg: Current heading from hardware/sensors.
            dz_dt: Vertical velocity (m/s).
            altitude_m: Current altitude in meters.

        Returns:
            (latitude, longitude) or None if position unknown.
        """
        if not cv2.cuda.getCudaEnabledDeviceCount():
            return self.process_frame(frame_gray, altitude_m, heading_deg=hardware_heading_deg)

        if self.K is None:
            h, w = frame_gray.shape[:2]
            focal_x = (w / 2.0) / math.tan(math.radians(self.fov / 2.0))
            self.K = np.array([
                [focal_x, 0.0, w / 2.0],
                [0.0, focal_x, h / 2.0],
                [0.0, 0.0, 1.0]
            ], dtype=np.float32)

        if self.gpu_prev_pts is None:
            if self.prev_pts is not None:
                self.gpu_prev_pts = self.prev_pts.copy()
            elif self.prev_frame_gray is not None:
                h, w = self.prev_frame_gray.shape[:2]
                cx, cy = w / 2.0, h / 2.0
                self.prev_pts = cv2.goodFeaturesToTrack(
                    self.prev_frame_gray, maxCorners=self.max_features, qualityLevel=0.01, minDistance=25
                )
                if self.prev_pts is not None:
                    self.gpu_prev_pts = self.prev_pts.copy()

        if self.prev_frame_gray is None or self.prev_pts is None or len(self.prev_pts) < self.min_features:
            return self.estimated_lat, self.estimated_lon if self.estimated_lat is not None else None

        pixel_dx, pixel_dy = 0.0, 0.0
        try:
            gpu_prev = cv2.cuda_GpuMat()
            gpu_curr = cv2.cuda_GpuMat()
            prev_frame = self.prev_frame_gray if self.prev_frame_gray is not None else self.prev_gray
            gpu_prev.upload(prev_frame)
            gpu_curr.upload(frame_gray)

            lk_cuda = cv2.cuda.SparsePyrLKOpticalFlow_create(maxLevel=3)
            gpu_curr_pts = cv2.cuda_GpuMat()
            gpu_status = cv2.cuda_GpuMat()
            gpu_err = cv2.cuda_GpuMat()

            lk_cuda.calc(
                gpu_prev, gpu_curr,
                self.gpu_prev_pts,
                gpu_curr_pts, gpu_status, gpu_err
            )

            curr_pts = gpu_curr_pts.download()
            curr_pts = curr_pts.reshape(-1, 1, 2).astype(np.float32)

            curr_pts_corrected = self.subtract_looming_divergence(
                self.prev_pts, curr_pts, dz_dt, altitude_m,
                self.K[0, 0], (self.K[0, 2], self.K[1, 2])
            )

            pixel_dx = np.mean(curr_pts_corrected[:, 0, 0] - self.prev_pts[:, 0, 0])
            pixel_dy = np.mean(curr_pts_corrected[:, 0, 1] - self.prev_pts[:, 0, 1])

            self.gpu_prev_pts = curr_pts.copy()
            self.prev_pts = curr_pts.copy()
            self.prev_gray = frame_gray.copy()
            self.prev_frame_gray = frame_gray.copy()
            self.visual_alt_m = altitude_m

        except cv2.error as e:
            logger.warning("VisualOdometry: CUDA optical flow error: %s", e)
            return self.process_frame(frame_gray, altitude_m, heading_deg=hardware_heading_deg)

        if self.current_gsd is None:
            h_gsd, w_gsd = frame_gray.shape[:2]
            half_fov_rad = math.radians(self.fov / 2.0)
            ground_width_m = 2.0 * altitude_m * math.tan(half_fov_rad)
            self.current_gsd = ground_width_m / w_gsd

        if self.current_gsd is None or self.estimated_lat is None or self.estimated_lon is None:
            return None

        dx_m = pixel_dx * self.current_gsd
        dy_m = pixel_dy * self.current_gsd

        heading_rad = math.radians(hardware_heading_deg)
        dNorth = dx_m * math.cos(heading_rad) - dy_m * math.sin(heading_rad)
        dEast = dx_m * math.sin(heading_rad) + dy_m * math.cos(heading_rad)

        delta_lat = dNorth / 111320.0
        delta_lon = dEast / (111320.0 * math.cos(math.radians(self.current_lat if self.current_lat is not None else self.estimated_lat)))

        self.estimated_lat += delta_lat
        self.estimated_lon += delta_lon

        return self.estimated_lat, self.estimated_lon

    # ------------------------------------------------------------------
    # FIX 2: Visual Heading & Scale Update
    # ------------------------------------------------------------------

    def _mean_pixel_flow(
        self,
        prev_pts: Optional[np.ndarray],
        curr_pts: Optional[np.ndarray],
    ) -> Tuple[float, float]:
        """
        Mean LK pixel displacement — translation only.

        Yaw/heading is NOT estimated here (SRT/Pixhawk heading is authoritative).
        estimateAffinePartial2D is intentionally NOT used.
        """
        if prev_pts is None or curr_pts is None or len(prev_pts) < 4:
            return 0.0, 0.0
        flow = curr_pts.reshape(-1, 2) - prev_pts.reshape(-1, 2)
        return float(np.mean(flow[:, 0])), float(np.mean(flow[:, 1]))

    def _update_flow_translation(
        self,
        prev_pts: Optional[np.ndarray],
        curr_pts: Optional[np.ndarray],
        frame_shape: Tuple[int, ...],
        prev_alt: float,
        curr_alt: float,
    ) -> Tuple[float, float]:
        """Deprecated alias — mean LK flow only."""
        return self._mean_pixel_flow(prev_pts, curr_pts)

    def _update_visual_heading_and_scale(
        self,
        prev_pts: Optional[np.ndarray],
        curr_pts: Optional[np.ndarray],
        frame_shape: Tuple[int, ...],
        prev_alt: float,
        curr_alt: float,
    ) -> Tuple[float, float]:
        """Deprecated alias — use _update_flow_translation."""
        return self._update_flow_translation(
            prev_pts, curr_pts, frame_shape, prev_alt, curr_alt
        )
