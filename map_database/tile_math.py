"""
map_database/tile_math.py — Standard Web Mercator (EPSG:3857) Tile Mathematics.

Implements all coordinate conversions required to map between geographic
coordinates (lat/lon WGS84), tile indices (x, y, z), and pixel positions
within a tile image.

All functions are stateless and safe to call from multiple threads.
"""

import math
import logging
from typing import Tuple

logger = logging.getLogger(__name__)

# Standard Web Mercator tile size in pixels
TILE_SIZE: int = 256


# ---------------------------------------------------------------------------
# Tile Index ↔ Geographic Coordinate Conversions
# ---------------------------------------------------------------------------

def lat_lon_to_tile(lat: float, lon: float, zoom: int) -> Tuple[int, int]:
    """
    Convert WGS84 latitude/longitude to tile indices at a given zoom level.

    Uses the standard Web Mercator (Slippy Map) formula.

    Args:
        lat: Latitude in decimal degrees (−85.05 … +85.05).
        lon: Longitude in decimal degrees (−180 … +180).
        zoom: Tile zoom level (0–22).

    Returns:
        (tile_x, tile_y) integer tile indices.

    Raises:
        ValueError: If zoom is outside [0, 22] or coordinates are invalid.
    """
    if not 0 <= zoom <= 22:
        raise ValueError(f"Zoom level {zoom} out of range [0, 22].")
    if not -85.05112878 <= lat <= 85.05112878:
        raise ValueError(f"Latitude {lat} out of Web Mercator range.")
    if not -180.0 <= lon <= 180.0:
        raise ValueError(f"Longitude {lon} out of range [-180, 180].")

    n: float = 2.0 ** zoom
    lat_rad: float = math.radians(lat)
    tile_x: int = int((lon + 180.0) / 360.0 * n)
    tile_y: int = int(
        (1.0 - math.log(math.tan(lat_rad) + 1.0 / math.cos(lat_rad)) / math.pi)
        / 2.0 * n
    )
    # Clamp to valid range
    max_idx = int(n) - 1
    tile_x = max(0, min(tile_x, max_idx))
    tile_y = max(0, min(tile_y, max_idx))
    return tile_x, tile_y


def tile_to_lat_lon(tile_x: int, tile_y: int, zoom: int) -> Tuple[float, float]:
    """
    Convert tile indices to the WGS84 lat/lon of the tile's **north-west corner**.

    Args:
        tile_x: Tile column index.
        tile_y: Tile row index.
        zoom:   Zoom level.

    Returns:
        (latitude, longitude) of the NW corner in decimal degrees.
    """
    n: float = 2.0 ** zoom
    lon: float = tile_x / n * 360.0 - 180.0
    lat_rad: float = math.atan(math.sinh(math.pi * (1.0 - 2.0 * tile_y / n)))
    lat: float = math.degrees(lat_rad)
    return lat, lon


def tile_bounds_lat_lon(
    tile_x: int, tile_y: int, zoom: int
) -> Tuple[float, float, float, float]:
    """
    Return the full geographic bounding box of a tile.

    Args:
        tile_x: Tile column index.
        tile_y: Tile row index.
        zoom:   Zoom level.

    Returns:
        (north, south, east, west) in decimal degrees.
    """
    north, west = tile_to_lat_lon(tile_x, tile_y, zoom)
    south, east = tile_to_lat_lon(tile_x + 1, tile_y + 1, zoom)
    return north, south, east, west


def pixel_to_lat_lon(
    px: float,
    py: float,
    tile_x: int,
    tile_y: int,
    zoom: int,
    tile_size: int = TILE_SIZE,
) -> Tuple[float, float]:
    """
    Convert a pixel position within a tile to WGS84 lat/lon.

    Args:
        px:        Pixel x-coordinate (0 = left edge).
        py:        Pixel y-coordinate (0 = top edge).
        tile_x:    Tile column index.
        tile_y:    Tile row index.
        zoom:      Zoom level.
        tile_size: Pixel dimension of one tile (default 256).

    Returns:
        (latitude, longitude) in decimal degrees.
    """
    n: float = 2.0 ** zoom
    # Global pixel coordinates
    global_px: float = (tile_x * tile_size + px)
    global_py: float = (tile_y * tile_size + py)

    lon: float = global_px / (tile_size * n) * 360.0 - 180.0
    lat_rad: float = math.atan(
        math.sinh(math.pi * (1.0 - 2.0 * global_py / (tile_size * n)))
    )
    lat: float = math.degrees(lat_rad)
    return lat, lon


def lat_lon_to_pixel(
    lat: float,
    lon: float,
    tile_x: int,
    tile_y: int,
    zoom: int,
    tile_size: int = TILE_SIZE,
) -> Tuple[float, float]:
    """
    Convert WGS84 lat/lon to a pixel position within a specific tile.

    Args:
        lat:       Latitude in decimal degrees.
        lon:       Longitude in decimal degrees.
        tile_x:    Tile column index.
        tile_y:    Tile row index.
        zoom:      Zoom level.
        tile_size: Pixel dimension of one tile (default 256).

    Returns:
        (px, py) pixel coordinates within the tile (may be outside [0, tile_size)).
    """
    n: float = 2.0 ** zoom
    lat_rad: float = math.radians(lat)
    # Global pixel coordinates
    global_px: float = (lon + 180.0) / 360.0 * n * tile_size
    global_py: float = (
        (1.0 - math.log(math.tan(lat_rad) + 1.0 / math.cos(lat_rad)) / math.pi)
        / 2.0 * n * tile_size
    )
    px: float = global_px - tile_x * tile_size
    py: float = global_py - tile_y * tile_size
    return px, py


# ---------------------------------------------------------------------------
# Geospatial Utilities
# ---------------------------------------------------------------------------

EARTH_RADIUS_M: float = 6_371_000.0  # Mean Earth radius in metres


def haversine_distance_m(
    lat1: float, lon1: float, lat2: float, lon2: float
) -> float:
    """
    Compute the great-circle distance between two WGS84 points (Haversine formula).

    Args:
        lat1: Latitude of point 1 in decimal degrees.
        lon1: Longitude of point 1 in decimal degrees.
        lat2: Latitude of point 2 in decimal degrees.
        lon2: Longitude of point 2 in decimal degrees.

    Returns:
        Distance in metres.
    """
    d_lat: float = math.radians(lat2 - lat1)
    d_lon: float = math.radians(lon2 - lon1)
    a: float = (
        math.sin(d_lat / 2.0) ** 2
        + math.cos(math.radians(lat1))
        * math.cos(math.radians(lat2))
        * math.sin(d_lon / 2.0) ** 2
    )
    return 2.0 * EARTH_RADIUS_M * math.asin(math.sqrt(a))


def tile_ground_resolution_m(lat: float, zoom: int, tile_size: int = TILE_SIZE) -> float:
    """
    Return the ground resolution (metres per pixel) at a given latitude and zoom.

    Args:
        lat:       Latitude in decimal degrees.
        zoom:      Zoom level.
        tile_size: Tile size in pixels (default 256).

    Returns:
        Ground resolution in metres per pixel.
    """
    return (
        math.cos(math.radians(lat))
        * 2.0 * math.pi * EARTH_RADIUS_M
        / (tile_size * 2.0 ** zoom)
    )


def neighbour_tiles(
    tile_x: int, tile_y: int, zoom: int, radius: int = 1
) -> list[Tuple[int, int]]:
    """
    Return all tile indices within a square radius around a centre tile.

    Args:
        tile_x:  Centre tile column.
        tile_y:  Centre tile row.
        zoom:    Zoom level (used for clamping).
        radius:  Search radius in tiles (1 → 3×3 grid, 2 → 5×5 grid, …).

    Returns:
        List of (tx, ty) tuples, excluding the centre tile itself,
        clamped to valid tile indices.
    """
    max_idx: int = int(2 ** zoom) - 1
    neighbours: list[Tuple[int, int]] = []
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dx == 0 and dy == 0:
                continue
            nx = max(0, min(tile_x + dx, max_idx))
            ny = max(0, min(tile_y + dy, max_idx))
            neighbours.append((nx, ny))
    return neighbours
