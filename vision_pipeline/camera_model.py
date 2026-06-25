"""
vision_pipeline/camera_model.py — Vision-Only Camera Transform Model.

FIX 1 (continued): This module provides the camera projection model used by
the main process for pixel→ground raycasting and optical flow displacement
conversion. It is now 100% vision-only:

  - NO MAVLink telemetry as input
  - NO IMU, barometer, or compass sensor dependencies
  - Heading, altitude, pitch, roll are set exclusively by:
      1. Homography decomposition results from background process (MAP_LOCK)
      2. Visual heading EMA filter (DEAD_RECKONING)
      3. Visual scale median filter (DEAD_RECKONING)
"""

import logging
import math
from typing import Optional, Tuple

import numpy as np

from config import K_CALIBRATION_WIDTH, K_CALIBRATION_HEIGHT

try:
    import cameratransform as ct
    HAS_CAMERATRANSFORM = True
except ImportError:
    HAS_CAMERATRANSFORM = False

logger = logging.getLogger(__name__)


# ── Vision-Only Pose State ────────────────────────────────────────────────────

class VisionPoseState:
    """
    Stores the current camera pose derived entirely from vision.

    Updated by:
      - HomographyDecomposer on MAP_LOCK
      - VisualOdometry EMA filters on DEAD_RECKONING

    This replaces the old TelemetryBuffer + MAVLink ATTITUDE dependency.
    """
    __slots__ = (
        'heading_deg', 'altitude_m', 'pitch_rad', 'roll_rad',
        'lat', 'lon', 'timestamp_us',
    )

    def __init__(
        self,
        heading_deg: float = 0.0,
        altitude_m: float = 100.0,
        pitch_rad: float = 0.0,
        roll_rad: float = 0.0,
    ):
        self.heading_deg = heading_deg
        self.altitude_m = altitude_m
        self.pitch_rad = pitch_rad
        self.roll_rad = roll_rad
        self.lat: Optional[float] = None
        self.lon: Optional[float] = None
        self.timestamp_us: int = 0

    def update_from_decomposition(self, decomp: dict) -> None:
        """
        Update pose from a homography decomposition result dict.

        Args:
            decomp: Dict from HomographyDecomposer.decompose_homography()
                     with keys: lat, lon, alt, heading, pitch, roll,
                     confidence, inliers, timestamp_us.
        """
        self.lat = decomp["lat"]
        self.lon = decomp["lon"]
        self.altitude_m = decomp["alt"]
        self.heading_deg = decomp["heading"]
        self.pitch_rad = decomp["pitch"]
        self.roll_rad = decomp["roll"]
        self.timestamp_us = decomp["timestamp_us"]

    def update_from_visual_odometry(
        self,
        heading_deg: float,
        altitude_m: float,
    ) -> None:
        """
        Update heading and altitude from visual odometry EMA/median filters.
        Called every frame during DEAD_RECKONING state.
        """
        self.heading_deg = heading_deg
        self.altitude_m = altitude_m

    def __repr__(self) -> str:
        return (
            f"VisionPoseState(heading={self.heading_deg:.1f}°, "
            f"alt={self.altitude_m:.1f}m, pitch={math.degrees(self.pitch_rad):.1f}°, "
            f"roll={math.degrees(self.roll_rad):.1f}°)"
        )


# ── Backward-compatible AttitudeStamp ─────────────────────────────────────────
# Kept for API compatibility with simulate_flight.py push calls.
# In the vision-only system, these are populated from decomposition results,
# NOT from MAVLink.

class AttitudeStamp:
    """Lightweight attitude record — now populated from vision decomposition only."""
    def __init__(self, timestamp_us: int, roll_rad: float, pitch_rad: float,
                 yaw_rad: float, alt_m: float):
        self.timestamp_us = timestamp_us
        self.roll_rad = roll_rad
        self.pitch_rad = pitch_rad
        self.yaw_rad = yaw_rad
        self.alt_m = alt_m

    def __repr__(self):
        return (f"AttitudeStamp(ts={self.timestamp_us}, roll={self.roll_rad:.3f}, "
                f"pitch={self.pitch_rad:.3f}, yaw={self.yaw_rad:.3f}, alt={self.alt_m:.1f})")


class TelemetryBuffer:
    """
    Backward-compatible stub. In vision-only mode, this buffer is populated
    from homography decomposition results and visual odometry estimates.
    Provides the same push/interpolate_at API so existing code doesn't break.
    """
    def __init__(self, max_age_us: int = 2_000_000):
        self._latest: Optional[AttitudeStamp] = None

    def push(self, stamp: AttitudeStamp):
        """Store latest attitude estimate (from vision, not MAVLink)."""
        self._latest = stamp

    def interpolate_at(self, query_ts_us: int) -> Optional[AttitudeStamp]:
        """Return latest attitude. No SLERP needed — vision updates are per-frame."""
        return self._latest


# ── Master Camera Model Class ──────────────────────────────────────────────────

class UAVCameraModel:
    """
    3D camera model for downward-facing UAV camera using cameratransform.

    Provides proper raycasting from image pixels to GPS coordinates,
    accounting for camera tilt, heading, altitude, and lens geometry.

    VISION-ONLY: All pose inputs come from homography decomposition
    or visual odometry — never from MAVLink telemetry.

    Falls back to flat-earth GSD calculation if cameratransform is unavailable.
    """

    def __init__(
        self,
        image_w: int = 640,
        image_h: int = 480,
        tilt_deg: float = 0.0,  # 0 = nadir (looking straight down)
        dem_path: Optional[str] = None,
    ) -> None:
        """
        Initialize camera with known intrinsics.

        Args:
            image_w:  Image width in pixels.
            image_h:  Image height in pixels.
            tilt_deg: Static camera tilt (0 = straight down).
            dem_path: Optional DEM file path for terrain raycast.
        """
        self._image_w = image_w
        self._image_h = image_h
        self._tilt_deg = tilt_deg
        self._cam = None
        self._current_lat: Optional[float] = None
        self._current_lon: Optional[float] = None
        self._current_alt: Optional[float] = None
        self._current_heading: float = 0.0

        # ── K-matrix calibration reference (Fix 1) ────────────────────────
        # The resolution at which FOV was calibrated.
        # All runtime rescaling uses a SINGLE ISOTROPIC scale factor
        # computed from this reference to prevent aspect-ratio distortion.
        self._calib_w = K_CALIBRATION_WIDTH
        self._calib_h = K_CALIBRATION_HEIGHT
        self._k_rescaled = False  # Log diagnostic on first rescale only

        # Vision-only pose state (replaces TelemetryBuffer for navigation)
        self.vision_pose = VisionPoseState()

        # Backward-compatible telemetry buffer (stub)
        self.telemetry_buffer = TelemetryBuffer()

        if HAS_CAMERATRANSFORM:
            # Calculate focal length from FOV using CALIBRATION resolution
            focal_px = self.calib_focal_px

            self._cam = ct.Camera(
                ct.RectilinearProjection(
                    focallength_px=focal_px,
                    image=(self._calib_w, self._calib_h),
                ),
                ct.SpatialOrientation(
                    elevation_m=100.0,
                    tilt_deg=tilt_deg,
                    heading_deg=0.0,
                    roll_deg=0.0,
                ),
            )
            logger.info(
                "UAVCameraModel initialized with cameratransform: "
                "focal=%.1fpx calib=%dx%d tilt=%.1f°",
                focal_px, self._calib_w, self._calib_h, tilt_deg,
            )
        else:
            logger.warning(
                "cameratransform not available — falling back to flat-earth GSD. "
                "Install with: pip install cameratransform"
            )

    def refresh_intrinsics(self) -> None:
        """Rebuild intrinsics after config.current_fov changes (per-run FOV sweep)."""
        if HAS_CAMERATRANSFORM:
            focal_px = self.calib_focal_px
            self._cam = ct.Camera(
                ct.RectilinearProjection(
                    focallength_px=focal_px,
                    image=(self._calib_w, self._calib_h),
                ),
                ct.SpatialOrientation(
                    elevation_m=100.0,
                    tilt_deg=self._tilt_deg,
                    heading_deg=0.0,
                    roll_deg=0.0,
                ),
            )
            logger.info(
                "UAVCameraModel intrinsics refreshed: focal=%.1fpx FOV=%.1f°",
                focal_px, self.fov_deg,
            )

    @property
    def fov_deg(self) -> float:
        import config
        return config.current_fov

    @property
    def calib_focal_px(self) -> float:
        import config
        return config.horizontal_focal_length_px(self._calib_w)

    @property
    def K(self) -> np.ndarray:
        focal = self.calib_focal_px
        return np.array([
            [focal, 0.0, self._calib_w / 2.0],
            [0.0, focal, self._calib_h / 2.0],
            [0.0, 0.0, 1.0],
        ], dtype=np.float32)

    @property
    def is_available(self) -> bool:
        """Return True if cameratransform is loaded and the camera model is active."""
        return self._cam is not None

    def scale_intrinsics(self, new_w: int, new_h: int) -> None:
        """
        Rescale camera intrinsics from calibration resolution to runtime resolution.

        CRITICAL FIX: Uses a SINGLE ISOTROPIC scale factor (min of sx, sy)
        to prevent aspect-ratio-induced scale distortion.

        Previous bug: when video aspect ratio (4:3 = 640×480) differs from
        calibration aspect ratio (16:9 = 1280×720), using separate sx/sy
        creates non-isotropic focal lengths → vertical GSD differs from
        horizontal GSD → ~1.33× scale error on one axis.

        Fix: always rescale from CALIBRATION resolution (not from previous
        _image_w/_image_h which becomes stale after first call), and use
        uniform scale factor = min(sx, sy) for isotropic projection.
        """
        if new_w <= 0 or new_h <= 0:
            logger.warning("UAVCameraModel.scale_intrinsics: invalid dimensions (%d, %d)", new_w, new_h)
            return

        if new_w == self._calib_w and new_h == self._calib_h:
            # Frame matches calibration — no rescaling needed
            self._image_w = new_w
            self._image_h = new_h
            return

        # ── ISOTROPIC scale factor from CALIBRATION resolution ────────────
        # Always compute from calibration baseline, not from a previously
        # rescaled state. This prevents drift from repeated rescaling.
        sx = new_w / self._calib_w
        sy = new_h / self._calib_h
        s_uniform = min(sx, sy)  # Isotropic: preserve FOV geometry

        # Compute rescaled focal length from calibration focal length
        runtime_focal_px = self.calib_focal_px * s_uniform

        self._image_w = new_w
        self._image_h = new_h

        # ── Diagnostic logging (first call only) ─────────────────────────
        if not self._k_rescaled:
            logger.info(
                "[K-RESCALE] calib=%dx%d → runtime=%dx%d | "
                "sx=%.4f sy=%.4f s_uniform=%.4f sx*sy=%.4f | "
                "calib_focal=%.2f → runtime_focal=%.2f",
                self._calib_w, self._calib_h, new_w, new_h,
                sx, sy, s_uniform, sx * sy,
                self.calib_focal_px, runtime_focal_px,
            )
            if abs(sx * sy - 4.9) < 1.0:
                logger.warning(
                    "[K-RESCALE] sx*sy=%.4f ≈ 4.9 — THIS CONFIRMS the "
                    "calibration-resolution mismatch reported in flight diagnostics. "
                    "Check K_CALIBRATION_WIDTH/HEIGHT in config.py.",
                    sx * sy,
                )
            self._k_rescaled = True

        if self._cam is not None:
            try:
                # Isotropic focal length (same for X and Y)
                self._cam.projection.focallength_x_px = float(runtime_focal_px)
                self._cam.projection.focallength_y_px = float(runtime_focal_px)

                # Principal point at center of runtime frame
                self._cam.projection.center_x_px = float(new_w / 2.0)
                self._cam.projection.center_y_px = float(new_h / 2.0)

                # Update image dimensions
                self._cam.projection.image_width_px = int(new_w)
                self._cam.projection.image_height_px = int(new_h)
            except Exception as e:
                logger.error(
                    "UAVCameraModel: Failed to rescale cameratransform intrinsics: %s. "
                    "Falling back to flat-earth GSD.", e
                )

    def _validate_and_rescale_K(self, frame_width: int, frame_height: int) -> None:
        import logging
        from config import K_CALIBRATION_WIDTH, K_CALIBRATION_HEIGHT

        calibrated_w = K_CALIBRATION_WIDTH
        calibrated_h = K_CALIBRATION_HEIGHT
        if calibrated_w is None or calibrated_h is None:
            raise RuntimeError("K_CALIBRATION_WIDTH and HEIGHT must be set in config.py.")

        sx = frame_width / calibrated_w
        sy = frame_height / calibrated_h

        if abs(sx - 1.0) > 0.01 or abs(sy - 1.0) > 0.01:
            logging.warning(
                f"Camera K rescaled: calibrated at {calibrated_w}x{calibrated_h}, "
                f"running at {frame_width}x{frame_height}. "
                f"Scale factors: sx={sx:.4f}, sy={sy:.4f}."
            )
            self.K[0, 0] *= sx
            self.K[1, 1] *= sy
            self.K[0, 2] *= sx
            self.K[1, 2] *= sy

    def update_pose(
        self,
        lat: float,
        lon: float,
        alt_m: float,
        heading_deg: float,
        tilt_deg: Optional[float] = None,
        roll_deg: float = 0.0,
        timestamp_us: Optional[int] = None,
        image_w: Optional[int] = None,
        image_h: Optional[int] = None,
    ) -> None:
        """
        Update camera extrinsics from current vision-derived state.

        In the vision-only system, these values come from:
          - HomographyDecomposer (MAP_LOCK state)
          - VisualOdometry EMA filters (DEAD_RECKONING state)

        Args:
            lat:         Current latitude (from vision pipeline).
            lon:         Current longitude (from vision pipeline).
            alt_m:       Current altitude AGL (from decomposition or visual scale).
            heading_deg: Current heading (from decomposition or visual heading).
            tilt_deg:    Camera tilt override (optional).
            roll_deg:    Camera roll (from decomposition).
            timestamp_us: Frame timestamp (optional).
            image_w:     Optional image width to scale intrinsics dynamically.
            image_h:     Optional image height to scale intrinsics dynamically.
        """
        if image_w is not None and image_h is not None:
            self.scale_intrinsics(image_w, image_h)

        logger.debug(
            "update_pose: alt=%.1fm, heading=%.1fdeg, "
            "tilt=%.1fdeg, roll=%.1fdeg",
            alt_m, heading_deg,
            tilt_deg if tilt_deg is not None else 0.0,
            roll_deg,
        )

        assert 5.0 <= alt_m <= 500.0, f"alt_m {alt_m} is outside the validated range [5.0, 500.0]"
        self._current_lat = lat
        self._current_lon = lon
        self._current_alt = alt_m
        self._current_heading = heading_deg

        if self._cam is not None:
            self._cam.orientation.elevation_m = alt_m
            self._cam.orientation.heading_deg = heading_deg
            self._cam.orientation.roll_deg = roll_deg
            if tilt_deg is not None:
                self._cam.orientation.tilt_deg = tilt_deg
            self._cam.setGPSpos(lat, lon, alt_m)

    def pixel_to_gps(self, u: float, v: float) -> Optional[Tuple[float, float]]:
        """
        Raycast a pixel coordinate (u, v) to the terrain/ground → (lat, lon).

        Args:
            u: Pixel x-coordinate.
            v: Pixel y-coordinate.

        Returns:
            (latitude, longitude) or None if projection fails.
        """
        if self._current_alt is None:
            raise RuntimeError("Camera model altitude has not been updated yet via update_pose()")
        if self._cam is not None and self._current_lat is not None:
            try:
                # Standard ground-plane projection
                gps = self._cam.gpsFromImage([u, v])
                if gps is not None and not np.any(np.isnan(gps)):
                    return float(gps[0]), float(gps[1])
            except Exception as e:
                logger.debug("cameratransform gpsFromImage failed: %s", e)

        # Fallback: flat-earth GSD calculation
        return self._pixel_to_gps_fallback(u, v)

    def _pixel_to_gps_fallback(
        self, u: float, v: float
    ) -> Optional[Tuple[float, float]]:
        """Flat-earth GSD fallback when cameratransform is unavailable."""
        if self._current_lat is None or self._current_lon is None:
            return None

        import config
        ground_width_m = config.ground_width_m(self._current_alt)
        gsd = ground_width_m / self._image_w

        # Pixel offset from image center
        dx_px = u - self._image_w / 2.0
        dy_px = v - self._image_h / 2.0

        # Convert to camera-frame metres
        cam_x_m = dx_px * gsd
        cam_y_m = dy_px * gsd

        # Rotate by heading to get North/East displacement
        yaw_rad = math.radians(self._current_heading)
        east_m = cam_x_m * math.cos(yaw_rad) + cam_y_m * math.sin(yaw_rad)
        north_m = -cam_x_m * math.sin(yaw_rad) + cam_y_m * math.cos(yaw_rad)

        lat = self._current_lat + north_m / 111139.0
        lon = self._current_lon + east_m / (
            111139.0 * math.cos(math.radians(self._current_lat))
        )
        return lat, lon

    def gps_to_pixel(
        self, lat: float, lon: float, alt: float = 0.0
    ) -> Optional[Tuple[float, float]]:
        """
        Back-project a GPS coordinate to image pixel coordinates.

        Args:
            lat: Latitude in decimal degrees.
            lon: Longitude in decimal degrees.
            alt: Altitude of the ground point (default 0).

        Returns:
            (u, v) pixel coordinates or None.
        """
        if self._current_alt is None:
            raise RuntimeError("Camera model altitude has not been updated yet via update_pose()")
        if self._cam is not None:
            try:
                px = self._cam.imageFromGPS([lat, lon, alt])
                if px is not None and not np.any(np.isnan(px)):
                    return float(px[0]), float(px[1])
            except Exception as e:
                logger.debug("cameratransform imageFromGPS failed: %s", e)
        return None

    def get_ground_footprint(
        self,
    ) -> Optional[list]:
        """
        Return the camera's current ground coverage polygon as GPS coords.

        Returns:
            List of (lat, lon) tuples forming the footprint polygon, or None.
        """
        if self._current_alt is None:
            raise RuntimeError("Camera model altitude has not been updated yet via update_pose()")
        if self._cam is not None:
            try:
                border = self._cam.getImageBorder()
                gps_border = self._cam.gpsFromSpace(border)
                if gps_border is not None:
                    return [(float(p[0]), float(p[1])) for p in gps_border
                            if not np.any(np.isnan(p[:2]))]
            except Exception as e:
                logger.debug("cameratransform getImageBorder failed: %s", e)
        return None

    def get_ground_projection_offset(
        self,
        altitude_m: float,
        pitch_rad: float,
        roll_rad: float,
    ) -> Tuple[float, float]:
        """
        Ground-plane offset of the optical centre caused by pitch and roll.

        Args:
            altitude_m:  AGL altitude from SRT telemetry.
            pitch_rad:   Pitch in radians (positive = nose up).
            roll_rad:    Roll in radians (positive = right wing down).

        Returns:
            (offset_north_m, offset_east_m): ground offset in metres.
        """
        offset_north_m = altitude_m * math.tan(pitch_rad)
        offset_east_m = altitude_m * math.tan(roll_rad)
        return offset_north_m, offset_east_m

    def compute_optical_flow_displacement(
        self,
        dx_px: float,
        dy_px: float,
    ) -> Optional[Tuple[float, float]]:
        """
        Convert optical flow pixel displacement to GPS displacement.

        Args:
            dx_px: Horizontal pixel displacement.
            dy_px: Vertical pixel displacement.

        Returns:
            (delta_lat, delta_lon) or None.
        """
        if self._current_alt is None:
            raise RuntimeError("Camera model altitude has not been updated yet via update_pose()")
        cx = self._image_w / 2.0
        cy = self._image_h / 2.0

        center_gps = self.pixel_to_gps(cx, cy)
        shifted_gps = self.pixel_to_gps(cx + dx_px, cy + dy_px)

        if center_gps is None or shifted_gps is None:
            return None

        d_lat = shifted_gps[0] - center_gps[0]
        d_lon = shifted_gps[1] - center_gps[1]
        return d_lat, d_lon
