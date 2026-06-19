"""
utils/geo_math.py — Geospatial Utility Functions.

Supplements tile_math.py with higher-level helpers used across the pipeline
(altitude-to-scale, bearing, dead-reckoning, etc.).
"""

import math
import logging
from typing import Tuple

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------
EARTH_RADIUS_M: float = 6_371_000.0


# --------------------------------------------------------------------------
# Altitude ↔ Ground Coverage
# --------------------------------------------------------------------------

def altitude_to_ground_width_m(altitude_m: float, fov_deg: float) -> float:
    """
    Estimate the ground width (metres) visible in the camera frame.

    Assumes a flat Earth approximation valid for low-altitude flight (<200 m).

    Args:
        altitude_m: AGL altitude in metres.
        fov_deg:    Camera horizontal field of view in degrees.

    Returns:
        Ground width in metres.
    """
    return 2.0 * altitude_m * math.tan(math.radians(fov_deg / 2.0))


def altitude_to_gsd_m(
    altitude_m: float, fov_deg: float, image_width_px: int
) -> float:
    """
    Compute Ground Sample Distance (metres per pixel) from altitude.

    Args:
        altitude_m:     AGL altitude in metres.
        fov_deg:        Camera horizontal FOV in degrees.
        image_width_px: Camera image width in pixels.

    Returns:
        GSD in metres per pixel.
    """
    ground_width = altitude_to_ground_width_m(altitude_m, fov_deg)
    return ground_width / image_width_px


# --------------------------------------------------------------------------
# Bearing & Dead-Reckoning
# --------------------------------------------------------------------------

def bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """
    Compute the initial bearing from point 1 to point 2.

    Args:
        lat1, lon1: Origin in decimal degrees.
        lat2, lon2: Destination in decimal degrees.

    Returns:
        Bearing in degrees [0, 360).
    """
    lat1_r = math.radians(lat1)
    lat2_r = math.radians(lat2)
    d_lon_r = math.radians(lon2 - lon1)
    x = math.sin(d_lon_r) * math.cos(lat2_r)
    y = math.cos(lat1_r) * math.sin(lat2_r) - math.sin(lat1_r) * math.cos(lat2_r) * math.cos(d_lon_r)
    bearing = math.degrees(math.atan2(x, y))
    return (bearing + 360.0) % 360.0


def dead_reckon(
    lat: float,
    lon: float,
    heading_deg: float,
    speed_mps: float,
    dt_s: float,
) -> Tuple[float, float]:
    """
    Estimate new position from current position using simple dead-reckoning.

    Uses flat-Earth approximation (valid for dt < 5 s and low speeds).

    Args:
        lat, lon:    Current position in decimal degrees.
        heading_deg: True heading (0 = North).
        speed_mps:   Ground speed in m/s.
        dt_s:        Time elapsed in seconds.

    Returns:
        (new_lat, new_lon) in decimal degrees.
    """
    distance_m = speed_mps * dt_s
    heading_r = math.radians(heading_deg)
    d_north = distance_m * math.cos(heading_r)
    d_east  = distance_m * math.sin(heading_r)
    # 1 degree lat ≈ 111_111 m
    new_lat = lat + d_north / 111_111.0
    new_lon = lon + d_east  / (111_111.0 * math.cos(math.radians(lat)))
    return new_lat, new_lon


# --------------------------------------------------------------------------
# Tilt Compensation
# --------------------------------------------------------------------------

def camera_offset_from_tilt(
    pitch_deg: float,
    roll_deg: float,
    altitude_m: float,
) -> Tuple[float, float]:
    """
    Estimate the ground-plane offset (metres) caused by camera tilt.

    This is used to correct the apparent image centre before converting
    pixel offset to lat/lon displacement.

    Args:
        pitch_deg:   Pitch angle in degrees (+ve = nose up).
        roll_deg:    Roll angle in degrees (+ve = right wing down).
        altitude_m:  AGL altitude in metres.

    Returns:
        (forward_offset_m, right_offset_m) — how far the ground footprint
        centre is displaced from directly below the UAV.
    """
    pitch_r = math.radians(pitch_deg)
    roll_r  = math.radians(roll_deg)
    forward_m = altitude_m * math.tan(pitch_r)
    right_m   = altitude_m * math.tan(roll_r)
    return forward_m, right_m


def pixel_offset_to_meters(
    dx_px: float,
    dy_px: float,
    gsd_m_per_px: float,
    yaw_deg: float = 0.0,
) -> Tuple[float, float]:
    """
    Convert a pixel offset (camera frame) to a ground displacement in metres,
    rotated by the UAV yaw so that X=East, Y=North.

    Args:
        dx_px:       Pixel offset in image X direction (right is positive).
        dy_px:       Pixel offset in image Y direction (down is positive).
        gsd_m_per_px: Ground sample distance in metres per pixel.
        yaw_deg:     UAV heading (degrees from North, clockwise).

    Returns:
        (east_m, north_m) ground displacement in metres.
    """
    # Camera-frame displacement
    cam_x_m = dx_px * gsd_m_per_px   # +East in camera frame (yaw=0)
    cam_y_m = -dy_px * gsd_m_per_px  # +North (image Y increases downward)

    # Rotate by yaw
    yaw_r = math.radians(yaw_deg)
    east_m  = cam_x_m * math.cos(yaw_r) - cam_y_m * math.sin(yaw_r)
    north_m = cam_x_m * math.sin(yaw_r) + cam_y_m * math.cos(yaw_r)
    return east_m, north_m


def offset_to_lat_lon(
    ref_lat: float,
    ref_lon: float,
    north_m: float,
    east_m: float,
) -> Tuple[float, float]:
    """
    Compute a new lat/lon from a reference point and a metric displacement.

    Args:
        ref_lat, ref_lon: Reference position in decimal degrees.
        north_m:          Northward displacement in metres (+ve = North).
        east_m:           Eastward displacement in metres (+ve = East).

    Returns:
        (new_lat, new_lon) in decimal degrees.
    """
    new_lat = ref_lat + north_m / 111_111.0
    new_lon = ref_lon + east_m / (111_111.0 * math.cos(math.radians(ref_lat)))
    return new_lat, new_lon
