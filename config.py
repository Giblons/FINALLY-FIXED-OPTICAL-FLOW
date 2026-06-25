"""
config.py — System-Wide Configuration for UAV GNSS-Denied Navigation System.

All tunable parameters are defined here. Edit the dataclass fields to match
your specific hardware and flight area before deploying.
"""

import os
import sys
import logging
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Bounding Box Helper
# ---------------------------------------------------------------------------

@dataclass
class BoundingBox:
    """Geographic bounding box for the flight area."""
    north: float
    south: float
    east: float
    west: float

    def __post_init__(self) -> None:
        if self.north <= self.south:
            raise ValueError(f"BoundingBox: north ({self.north}) must be > south ({self.south})")
        if self.east <= self.west:
            raise ValueError(f"BoundingBox: east ({self.east}) must be > west ({self.west})")

    def contains(self, lat: float, lon: float) -> bool:
        """Return True if the given lat/lon falls within this bounding box."""
        return self.south <= lat <= self.north and self.west <= lon <= self.east

    def __repr__(self) -> str:
        return (
            f"BoundingBox(N={self.north}, S={self.south}, "
            f"E={self.east}, W={self.west})"
        )


# ---------------------------------------------------------------------------
# Navigation State Machine Constants
# ---------------------------------------------------------------------------

NAV_STATE_BOOTSTRAPPING: int = 0    # No position known, gate fully open
NAV_STATE_MAP_LOCK: int = 1         # Absolute position confirmed recently
NAV_STATE_DEAD_RECKONING: int = 2   # Map lock lost, LK propagating


# ---------------------------------------------------------------------------
# GSD Lookup Table (metres per pixel at equator, by zoom level)
# ---------------------------------------------------------------------------

_GSD_EQUATOR_TABLE = {
    14: 9.555,
    15: 4.777,
    16: 2.388,
    17: 1.194,
    18: 0.597,
    19: 0.299,
    20: 0.149,
}


def gsd_lookup(zoom: int, latitude_deg: float = 0.0) -> float:
    """
    Return latitude-corrected Ground Sample Distance in metres per pixel.

    Args:
        zoom: Tile zoom level (14–20).
        latitude_deg: Observer latitude in decimal degrees.

    Returns:
        GSD in metres per pixel, corrected for latitude.
    """
    import math
    gsd_eq = _GSD_EQUATOR_TABLE.get(zoom, 0.597)
    return gsd_eq * math.cos(math.radians(latitude_deg))


# ---------------------------------------------------------------------------
# Gate Configuration Constants
# ---------------------------------------------------------------------------

GATE_BASE_THRESHOLD_M: float = 150.0       # Base motion constraint gate (metres)
GATE_INLIER_HARD_FLOOR: int = 12           # Never relaxed (except BOOTSTRAPPING)
GATE_BOOTSTRAP_INLIER_FLOOR: int = 20      # Stricter for bootstrap confirmation
GATE_BOOTSTRAP_CONFIDENCE: float = 0.70    # Required confidence for bootstrap lock
GATE_RECOVERY_CONFIDENCE: float = 0.50     # Snap re-anchor trigger (relaxed from 0.65)
GATE_RECOVERY_INLIERS: int = 12            # Snap re-anchor inlier requirement (relaxed from 20)

# Altitude sanity bounds (metres AGL)
ALTITUDE_MIN_M: float = 5.0
ALTITUDE_MAX_M: float = 500.0

# Visual heading EMA filter
ALPHA_HEADING: float = 0.15                # EMA smoothing factor
HEADING_OUTLIER_RAD: float = 0.35          # ~20° max frame delta
HEADING_MIN_INLIERS: int = 12             # estimateAffinePartial2D minimum

# Scale estimation
SCALE_WINDOW_SIZE: int = 15                # Sliding window for median filter
SCALE_MIN: float = 0.95
SCALE_MAX: float = 1.05

# LK delta history for re-anchoring
LK_HISTORY_MAXLEN: int = 300

# ── K-Matrix Calibration Reference Resolution ────────────────────────────────
# The resolution at which camera_fov_deg (104°) was measured/calibrated.
# All runtime pixel→metre conversions rescale focal length relative to this.
# MUST match the resolution used during camera calibration.
K_CALIBRATION_WIDTH: int = 1280
K_CALIBRATION_HEIGHT: int = 720

# ── VO Displacement Sanity Cap ────────────────────────────────────────────────
# Maximum allowed VO displacement per frame (metres).
VO_MAX_DISPLACEMENT_M: float = 3.0

# Below this ground speed (m/s), freeze VO integration (hover / landed).
VO_MIN_GS_MPS: float = 0.04

# Allow map matching below MIN_MATCHING_ALTITUDE_M during extended DR recovery.
MIN_RECOVERY_MATCH_ALT_M: float = 5.0
RECOVERY_MATCH_LOST_FRAMES: int = 45

# Reject map-lock snaps farther than this from SRT hint during climb / early flight.
CORRECTION_MAX_HINT_DIST_M: float = 35.0
CORRECTION_MAX_HINT_DIST_RECOVERY_M: float = 55.0
# Hard ceiling — never accept beyond this from SRT unless exceptional match quality.
CORRECTION_HINT_ABS_MAX_M: float = 45.0
CORRECTION_FIRST_LOCK_MAX_HINT_M: float = 25.0

# Use VO position as matcher search centre only while recently locked.
SEARCH_VO_CENTER_MAX_LOST_FRAMES: int = 30

# Keep NAV:MAP_LOCK for this many frames after last accepted correction (~3 s @ 30 Hz).
MAP_LOCK_HOLD_FRAMES: int = 90

# Clamp VO step to ground_speed * dt * factor (prevents GSD overshoot).
VO_SPEED_CLAMP_FACTOR: float = 1.25  # legacy alias → VO_SPEED_CLAMP_FACTOR_GROUND

VO_MAX_HEADING_MISMATCH_DEG: float = 90.0
VO_LOW_ALT_HEADING_MISMATCH_DEG: float = 60.0
VO_SPEED_FLOOR_MIN_EXPECTED_M: float = 0.0005
VO_RANSAC_SEED: int = 42
VO_SCALE_ZOOM_THRESHOLD: float = 0.012
VO_SCALE_TRANSLATION_DAMP: float = 0.15
VO_SPEED_FLOOR_RATIO_GROUND: float = 0.40
# Cruise: floor when flow under-reports; ceiling caps wide-FOV over-travel.
VO_SPEED_FLOOR_RATIO_CRUISE: float = 0.90
VO_SPEED_CEILING_RATIO_CRUISE: float = 1.05
VO_SPEED_CLAMP_FACTOR_GROUND: float = 1.25
VO_SPEED_CLAMP_FACTOR_CRUISE: float = 1.35
VO_CRUISE_MIN_GS_MPS: float = 2.0
# Climb: looming dominates; never substitute airspeed or speed-floor horizontal motion.
VO_CLIMB_VERT_RATE_MPS: float = 1.0
VO_CLIMB_CLAMP_FACTOR: float = 1.15
VO_CLIMB_SPEED_FLOOR_RATIO: float = 0.0
VO_AIRSPEED_CAP_MIN_GS_MPS: float = 0.5

# ── Minimum Altitude for Map Matching ─────────────────────────────────────────
# Below this altitude, camera GSD is too fine to match satellite tiles at Z18-Z20.
# Attempting to match produces zero inliers and corrupts confidence statistics.
# Disable map matching entirely; run translation-only VO.
MIN_MATCHING_ALTITUDE_M: float = 20.0
MIN_MATCH_ALT_M: float = 20.0          # alias — below this: VO only, no matching
OPTIMAL_MATCH_ALT_M: float = 100.0     # above this: full pipeline GSD alignment
VO_CRUISE_ALT_M: float = MIN_MATCHING_ALTITUDE_M

# ── Adaptive Gate Constants ───────────────────────────────────────────────────
# Velocity-proportional gate expansion: threshold = base + α · Δt · v_est
GATE_DRIFT_RATE_MPS: float = 5.0       # Assumed max VO drift rate (m/s)
GATE_MAX_THRESHOLD_M: float = 800.0    # Absolute ceiling for gate expansion
GATE_RECOVERY_OPEN_M: float = 500.0    # Gate size during extended recovery (lost_frames > 200)


# ---------------------------------------------------------------------------
# Main Configuration Dataclass
# ---------------------------------------------------------------------------

@dataclass
class SystemConfig:
    """
    Master configuration for the UAV GNSS-Denied Navigation System.

    All fields have sensible defaults tuned for the Radxa Cubie A7Z SBC.
    Override fields as needed for your hardware.
    """

    # --- Hardware ---
    sbc_model: str = "Radxa Cubie A7Z"
    sbc_ram_gb: int = 8
    camera_type: str = "MIPI CSI"          # "MIPI CSI" or "USB"
    camera_index: int = 0                   # cv2.VideoCapture index (USB fallback)
    camera_fov_deg: float = 104.0            # Horizontal FOV in degrees
    camera_width: int = 1280                # Capture resolution width
    camera_height: int = 720                # Capture resolution height

    # --- Database ---
    mbtiles_source_path: str = "source_map.mbtiles"

    # --- Flight Area ---
    # ⚠️  CRITICAL: Update this bbox to your actual flight test coordinates!
    flight_test_bbox: BoundingBox = field(
        default_factory=lambda: BoundingBox(
            # Yunlin County, Taiwan — maguang.waypoints area + ~200m padding.
            # Waypoint extremes: N=23.7280, S=23.7209, E=120.3799, W=120.3744
            north=23.730, south=23.719,
            east=120.382, west=120.372
        )
    )

    # --- Map / Zoom ---
    zoom_level: int = 18

    # --- Vision Pipeline ---
    target_update_hz: int = 10
    confidence_threshold: float = 0.35     # MAP_LOCK gate — tuned for low-texture cropland
    initial_search_grid: int = 2           # Starting search radius (tiles)
    max_search_radius: int = 8             # Maximum search radius (tiles)
    min_matches_required: int = 15         # Minimum feature matches for RANSAC
    homography_loop_frame_limit: int = 50  # Frames on same tile before warning

    # --- GPU ---
    use_gpu: bool = False                  # Set True only on Jetson with CUDA


    # --- NMEA Serial Output ---
    nmea_port: str = "/dev/ttyS0"          # UART port to ArduPilot GPS input
    nmea_baud: int = 115200
    nmea_fix_quality: int = 1              # 1=GPS fix (EKF-compatible)
    nmea_num_sats: int = 12               # Spoofed satellite count

    # --- Logging ---
    log_level: str = "INFO"
    log_file: Optional[str] = "uav_gnss_denied.log"

    # ---------------------------------------------------------------------------

    def loop_period_s(self) -> float:
        """Return the desired loop period in seconds."""
        return 1.0 / self.target_update_hz


# ---------------------------------------------------------------------------
# Singleton Config Instance
# ---------------------------------------------------------------------------

# Import this object everywhere instead of instantiating SystemConfig() locally.
CONFIG = SystemConfig()


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_config(
    cfg: SystemConfig = CONFIG,
    db_path: Optional[str] = None,
) -> bool:
    """
    Validate the system configuration and print a pre-flight checklist.

    Args:
        cfg: The SystemConfig instance to validate.
        db_path: Runtime --db path (.mbtiles); validated when provided.

    Returns:
        True if all checks pass, False if critical errors are found.
    """
    errors: list[str] = []
    warnings: list[str] = []

    # --- Print header ---
    separator = "=" * 60
    print(separator)
    print("  UAV GNSS-Denied Navigation — Pre-Flight Config Check")
    print(separator)

    # --- BBOX reminder ---
    print(f"\n  ⚠️  FLIGHT TEST BBOX: {cfg.flight_test_bbox}")
    print("      Confirm this covers your actual flight area!\n")

    # --- Map database (--db) ---
    if db_path is not None:
        if os.path.isfile(db_path):
            size_mb = os.path.getsize(db_path) / 1024 ** 2
            print(f"  [OK] Map database: {db_path} ({size_mb:.1f} MB)")
        else:
            errors.append(f"Map database not found: '{db_path}'")

    # --- Serial ports ---
    if not os.path.exists(cfg.nmea_port):
        warnings.append(f"NMEA output port '{cfg.nmea_port}' not found. Simulation mode may be active.")
    else:
        print(f"  [OK] NMEA output port: {cfg.nmea_port}")

    # --- Confidence threshold ---
    if not 0.1 <= cfg.confidence_threshold <= 1.0:
        errors.append(
            f"CONFIDENCE_THRESHOLD ({cfg.confidence_threshold}) must be in [0.1, 1.0]."
        )

    # --- Zoom level ---
    if not 14 <= cfg.zoom_level <= 20:
        warnings.append(
            f"ZOOM_LEVEL ({cfg.zoom_level}) is outside typical flight range [14, 20]."
        )

    # --- Hz ---
    if cfg.target_update_hz < 1 or cfg.target_update_hz > 50:
        errors.append(f"TARGET_UPDATE_HZ ({cfg.target_update_hz}) must be in [1, 50].")

    # --- Print results ---
    print()
    if warnings:
        for w in warnings:
            print(f"  [WARN] {w}")
    if errors:
        for e in errors:
            print(f"  [ERROR] {e}")

    print()
    if errors:
        print("  ❌ Config validation FAILED — resolve errors before flight.")
        print(separator)
        return False

    print("  ✅ Config validation PASSED.")
    print(separator)
    return True


# ---------------------------------------------------------------------------
# Entry point for quick inspection
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    ok = validate_config()
    sys.exit(0 if ok else 1)


# ---------------------------------------------------------------------------
# Runtime FOV / geometry (mutable during FOV sweep & benchmark runs)
# ---------------------------------------------------------------------------

import math as _math

# AVerMedia PW313 @ 640×480 (4:3): horizontal FOV ≈ 65°
RESOLUTION_W: int = 640
RESOLUTION_H: int = 480
PW313_FOV_HORIZONTAL_DEG: float = 65.0
DEFAULT_CAMERA_FOV_DEG: float = PW313_FOV_HORIZONTAL_DEG

current_fov: float = DEFAULT_CAMERA_FOV_DEG
flight_test_bbox: Optional[BoundingBox] = None


def horizontal_focal_length_px(
    image_width_px: int,
    fov_deg: Optional[float] = None,
) -> float:
    """Pinhole focal length in pixels for the given horizontal FOV."""
    fov = fov_deg if fov_deg is not None else current_fov
    half_rad = _math.radians(fov / 2.0)
    return (image_width_px / 2.0) / _math.tan(half_rad)


def ground_width_m(altitude_m: float, fov_deg: Optional[float] = None) -> float:
    """Ground swath width (m) visible at AGL for the active horizontal FOV."""
    fov = fov_deg if fov_deg is not None else current_fov
    return 2.0 * altitude_m * _math.tan(_math.radians(fov / 2.0))


def ground_gsd_m_per_px(
    altitude_m: float,
    image_width_px: int,
    fov_deg: Optional[float] = None,
) -> float:
    """Metres per pixel at AGL (horizontal ground sampling distance)."""
    if image_width_px <= 0:
        return 0.0
    return ground_width_m(altitude_m, fov_deg) / image_width_px
