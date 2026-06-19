"""
vision_pipeline/spiral_search.py — Discrete Geometric Search & Multi-Tile Aggregator.

This module implements a localized spiral search algorithm at Zoom 18 slippy map
boundaries and the Multi-Tile Aggregation mathematical logic using shapely
to merge adjacent features and compute their true physical area.
"""

import logging
import math
import os
import pickle
from typing import Dict, Generator, List, Optional, Tuple

import numpy as np
from shapely.geometry import Polygon, MultiPolygon
from shapely.ops import unary_union

logger = logging.getLogger(__name__)

# EPSG:3857 & WGS84 Ellipsoid constants
EARTH_RADIUS = 6378137.0  # R_E in meters
MERCATOR_MAX = 20037508.342789244  # pi * R_E

# Zoom 18 Constants
ZOOM_LEVEL_18 = 18
SLIPPY_MAX_18 = 262143  # (2^18 - 1)


# ---------------------------------------------------------------------------
# Coordinate Projection Mathematics
# ---------------------------------------------------------------------------

def tile_to_mercator_bounds(tx: int, ty: int, zoom: int = ZOOM_LEVEL_18) -> Tuple[float, float, float, float]:
    """
    Calculate Mercator EPSG:3857 coordinate bounds of a slippy map tile.
    
    Args:
        tx: Slippy tile column
        ty: Slippy tile row
        zoom: Zoom level
        
    Returns:
        (x_min, y_min, x_max, y_max) in meters.
    """
    n = 2.0 ** zoom
    width_m = (2.0 * MERCATOR_MAX) / n
    
    # Left (West) and Top (North)
    x_min = -MERCATOR_MAX + tx * width_m
    y_max = MERCATOR_MAX - ty * width_m
    
    # Right (East) and Bottom (South)
    x_max = x_min + width_m
    y_min = y_max - width_m
    
    return x_min, y_min, x_max, y_max


def tile_pixel_to_mercator(
    u: float, v: float, tx: int, ty: int, zoom: int = ZOOM_LEVEL_18, tile_size: int = 256
) -> Tuple[float, float]:
    """
    Project local tile pixel coordinates (u, v) -> EPSG:3857 Mercator meters (x, y).
    
    Args:
        u: Horizontal coordinate [0, tile_size]
        v: Vertical coordinate [0, tile_size]
        tx, ty: Tile coordinates
        zoom: Zoom level
        tile_size: Pixel size of tile
        
    Returns:
        (x_mercator, y_mercator) in meters.
    """
    x_min, y_min, x_max, y_max = tile_to_mercator_bounds(tx, ty, zoom)
    
    # Map u, v linearly to x, y bounds
    x = x_min + (u / tile_size) * (x_max - x_min)
    y = y_max - (v / tile_size) * (y_max - y_min)
    return x, y


def mercator_to_wgs84(x: float, y: float) -> Tuple[float, float]:
    """
    Project EPSG:3857 Mercator meters -> WGS84 Lat/Lon.
    
    Args:
        x: Easting in meters
        y: Northing in meters
        
    Returns:
        (lat, lon) in decimal degrees.
    """
    lon = (x / EARTH_RADIUS) * (180.0 / math.pi)
    lat = (2.0 * math.atan(math.exp(y / EARTH_RADIUS)) - math.pi / 2.0) * (180.0 / math.pi)
    return lat, lon


def get_mercator_area_scale_factor(lat_deg: float) -> float:
    """
    Compute area scale factor squared to correct projected Mercator area to ellipsoidal/physical area.
    True Area = Projected Area * cos(lat)^2
    
    Args:
        lat_deg: Latitude in decimal degrees
        
    Returns:
        Scale correction factor in range [0, 1].
    """
    lat_rad = math.radians(lat_deg)
    return math.cos(lat_rad) ** 2


# ---------------------------------------------------------------------------
# Spiral Search Generator
# ---------------------------------------------------------------------------

class TileSpiralSearch:
    """
    Generates tile coordinates (X, Y) radiating outwards from a center (X0, Y0)
    in expanding concentric Chebyshev grids (1x1, 3x3, 5x5, ...).
    
    Guarantees that index calculations outside absolute slippy map boundaries 
    are skipped gracefully.
    """

    def __init__(self, cx: int, cy: int, max_radius: int, zoom: int = ZOOM_LEVEL_18) -> None:
        """
        Args:
            cx: Center column coordinate
            cy: Center row coordinate
            max_radius: Maximum radius to search
            zoom: Slippy map zoom level
        """
        self.cx = cx
        self.cy = cy
        self.max_radius = max_radius
        self.zoom = zoom
        self.max_val = 2 ** zoom

    def is_valid(self, x: int, y: int) -> bool:
        """Verify slippy map coordinate range."""
        return 0 <= x < self.max_val and 0 <= y < self.max_val

    def generate(self) -> Generator[Tuple[int, int], None, None]:
        """
        Yields (X, Y) tile coordinates sequentially in a continuous outward spiral.
        """
        # Yield the center tile (1x1 grid / radius 0)
        if self.is_valid(self.cx, self.cy):
            yield self.cx, self.cy

        for r in range(1, self.max_radius + 1):
            # 1. Right edge (top-right down to bottom-right)
            for y in range(self.cy - r + 1, self.cy + r + 1):
                if self.is_valid(self.cx + r, y):
                    yield self.cx + r, y

            # 2. Bottom edge (bottom-right left to bottom-left)
            for x in range(self.cx + r - 1, self.cx - r - 1, -1):
                if self.is_valid(x, self.cy + r):
                    yield x, self.cy + r

            # 3. Left edge (bottom-left up to top-left)
            for y in range(self.cy + r - 1, self.cy - r - 1, -1):
                if self.is_valid(self.cx - r, y):
                    yield self.cx - r, y

            # 4. Top edge (top-left right to top-right corner)
            for x in range(self.cx - r + 1, self.cx + r + 1):
                if self.is_valid(x, self.cy - r):
                    yield x, self.cy - r


# ---------------------------------------------------------------------------
# Multi-Tile Aggregator
# ---------------------------------------------------------------------------

class MultiTileAggregator:
    """
    Handles retrieval, coordinate projection, geometry merging, and physical area 
    calculations for chunks spanning the intersection of adjacent slippy map tiles.
    """

    def __init__(self, db_base_dir: str, zoom: int = ZOOM_LEVEL_18) -> None:
        """
        Args:
            db_base_dir: Base directory path to individual Z/X/Y.pkl files.
            zoom: Zoom level (default: 18)
        """
        self.db_base_dir = db_base_dir
        self.zoom = zoom

    def load_tile_pkl(self, tx: int, ty: int) -> Optional[Dict]:
        """
        Load an individual tile .pkl file dynamically in O(1) time.
        
        Args:
            tx: Tile column index
            ty: Tile row index
            
        Returns:
            Dictionary containing tile image, bounds, and custom features list,
            or None if the file does not exist.
        """
        pkl_path = os.path.join(self.db_base_dir, str(self.zoom), str(tx), f"{ty}.pkl")
        if not os.path.isfile(pkl_path):
            return None
            
        try:
            with open(pkl_path, "rb") as fh:
                return pickle.load(fh)
        except Exception as e:
            logger.error("Failed to load .pkl file at %s: %s", pkl_path, e)
            return None

    def aggregate_adjacent_chunks(
        self,
        adjacent_tiles: List[Tuple[int, int]],
        feature_id: str
    ) -> Tuple[Optional[Polygon | MultiPolygon], float]:
        """
        Retrieves up to 4 adjacent tiles, projects and merges geometries matching feature_id,
        and computes the true physical area corrected for Mercator latitude distortion.
        
        Args:
            adjacent_tiles: List of up to 4 tile tuples [(X1, Y1), (X2, Y2), ...]
            feature_id: Unique string key identifying the cross-tile visual feature
            
        Returns:
            A tuple (merged_geometry_epsg3857, true_physical_area_m2)
        """
        polygons_in_meters = []
        
        for tx, ty in adjacent_tiles:
            tile_data = self.load_tile_pkl(tx, ty)
            if tile_data is None:
                continue
                
            # Expect a list of feature dicts: [{"id": "A", "polygon": [(u1, v1), ...]}]
            features = tile_data.get("features", [])
            for feat in features:
                if feat.get("id") == feature_id:
                    pixel_poly = feat.get("polygon", [])
                    if len(pixel_poly) < 3:
                        continue
                        
                    # Project local pixels (0..256) into Mercator meters (EPSG:3857)
                    mercator_coords = []
                    for u, v in pixel_poly:
                        x_m, y_m = tile_pixel_to_mercator(u, v, tx, ty, self.zoom)
                        mercator_coords.append((x_m, y_m))
                        
                    try:
                        # Construct a valid shapely Polygon in meters
                        poly = Polygon(mercator_coords)
                        if poly.is_valid:
                            polygons_in_meters.append(poly)
                        else:
                            # Clean geometry if slightly self-intersecting
                            cleaned = poly.buffer(0)
                            if not cleaned.is_empty:
                                polygons_in_meters.append(cleaned)
                    except Exception as e:
                        logger.warning("Invalid polygon geometry generated: %s", e)

        if not polygons_in_meters:
            return None, 0.0

        # Perform the unified mathematical union in O(1) / native speed
        try:
            merged_geom = unary_union(polygons_in_meters)
        except Exception as e:
            logger.error("Failed to union geometries: %s", e)
            return None, 0.0

        if merged_geom.is_empty:
            return None, 0.0

        # -------------------------------------------------------------------
        # Latitude Area Scale Correction
        # -------------------------------------------------------------------
        # Get the centroid in Mercator meters to evaluate true local latitude
        centroid_x = merged_geom.centroid.x
        centroid_y = merged_geom.centroid.y
        lat_deg, _ = mercator_to_wgs84(centroid_x, centroid_y)
        
        # True Area = Projected Area * cos^2(lat)
        projected_area = merged_geom.area
        scale_factor = get_mercator_area_scale_factor(lat_deg)
        true_physical_area = projected_area * scale_factor

        logger.debug(
            "[AGGREGATOR] Feature '%s' unioned: projected=%.1f m², true=%.1f m² (lat=%.5f°, scale=%.4f)",
            feature_id, projected_area, true_physical_area, lat_deg, scale_factor
        )

        return merged_geom, true_physical_area
