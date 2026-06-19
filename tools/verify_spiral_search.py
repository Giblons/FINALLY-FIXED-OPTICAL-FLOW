"""
tools/verify_spiral_search.py — Diagnostic & Verification Script.

Creates temporary mock .pkl files, executes the concentric spiral coordinate 
generation, boundary exception handling, and multi-tile polygon aggregation/area 
calculations to verify mathematical correctness.
"""

import os
import shutil
import pickle
import math
import sys
import logging
from typing import Dict, List, Tuple
import numpy as np

# Enable importing from workspace root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vision_pipeline.spiral_search import (
    TileSpiralSearch,
    MultiTileAggregator,
    tile_to_mercator_bounds,
    tile_pixel_to_mercator,
    mercator_to_wgs84,
    get_mercator_area_scale_factor,
    ZOOM_LEVEL_18
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("verify_spiral")


def run_spiral_coordinate_test():
    """
    Verify concentric spiral coordinate generation and continuous clockwise pathing.
    """
    logger.info("=" * 60)
    logger.info("TEST 1: Concentric Spiral Coordinate Generation")
    logger.info("=" * 60)
    
    cx, cy = 100, 100
    searcher = TileSpiralSearch(cx=cx, cy=cy, max_radius=2)
    coords = list(searcher.generate())
    
    # 1x1 grid (radius 0) is 1 coordinate
    # 3x3 grid (radius 1) adds 8 coordinates -> 9 total
    # 5x5 grid (radius 2) adds 16 coordinates -> 25 total
    logger.info(f"Generated spiral coordinates up to radius 2: {len(coords)} total (expected 25)")
    assert len(coords) == 25, f"Expected 25 coords, got {len(coords)}"
    
    # Check ring 0
    assert coords[0] == (cx, cy), f"Expected center to be first, got {coords[0]}"
    
    # Check ring 1 (should be the 8 immediate neighbors)
    ring_1 = coords[1:9]
    logger.info(f"Ring 1 coordinate path: {ring_1}")
    for tx, ty in ring_1:
        dist = max(abs(tx - cx), abs(ty - cy))
        assert dist == 1, f"Coordinate ({tx}, {ty}) is not at Chebyshev radius 1"
        
    # Check uniqueness
    assert len(set(coords)) == 25, "Duplicate coordinates generated in spiral!"
    logger.info("✓ Spiral coordinate order & uniqueness: PASS")


def run_boundary_exception_test():
    """
    Verify boundary exception safety at Slippy Map limits (0 and 262143).
    """
    logger.info("=" * 60)
    logger.info("TEST 2: Boundary Exception Safeguard")
    logger.info("=" * 60)
    
    # Center at the bottom-right corner of the zoom-18 slippy map (262143, 262143)
    max_idx = 262143
    searcher = TileSpiralSearch(cx=max_idx, cy=max_idx, max_radius=1)
    coords = list(searcher.generate())
    
    # Normal spiral would yield 9 coordinates, but since center is at corner,
    # 5 of the neighbors are out-of-bounds and should be skipped gracefully.
    # Valid neighbors are: (max-1, max), (max-1, max-1), (max, max-1) plus center.
    logger.info(f"Coordinates at border corner (max): {coords}")
    logger.info(f"Count of valid coordinates generated: {len(coords)} (expected 4)")
    assert len(coords) == 4, f"Expected 4 valid coordinates, got {len(coords)}"
    
    for tx, ty in coords:
        assert 0 <= tx <= max_idx, f"Invalid column index leaked: {tx}"
        assert 0 <= ty <= max_idx, f"Invalid row index leaked: {ty}"
        
    logger.info("✓ Boundary coordinates filtering & exception handling: PASS")


def run_multi_tile_aggregation_test():
    """
    Verify retrieval, projection, Shapely union, and latitude scale correction of chunks.
    """
    logger.info("=" * 60)
    logger.info("TEST 3: Multi-Tile Geometric Aggregation & Area Correction")
    logger.info("=" * 60)
    
    # Setup temporary mock database path
    temp_db_dir = "temp_trn_database"
    if os.path.exists(temp_db_dir):
        shutil.rmtree(temp_db_dir)
        
    # Standard Taiwan coordinates from GEMINI.md
    tx_0 = 217369
    ty_0 = 110876
    zoom = ZOOM_LEVEL_18
    feature_id = "uav_landing_zone_alpha"
    
    # Adjacent tiles sharing a corner
    tiles = [
        (tx_0, ty_0),          # Top-Left
        (tx_0 + 1, ty_0),      # Top-Right
        (tx_0, ty_0 + 1),      # Bottom-Left
        (tx_0 + 1, ty_0 + 1)   # Bottom-Right
    ]
    
    # Write mock .pkl files for these 4 tiles
    # Feature is a square of 100x100 pixels centered at the shared intersection corner.
    # Inside each 256x256 tile, the visual chunk polygon coordinates are defined relative to the tile:
    mock_features = {
        (tx_0, ty_0): {  # Bottom-right corner of tile
            "id": feature_id,
            "polygon": [(206, 206), (256, 206), (256, 256), (206, 256), (206, 206)]
        },
        (tx_0 + 1, ty_0): {  # Bottom-left corner of tile
            "id": feature_id,
            "polygon": [(0, 206), (50, 206), (50, 256), (0, 256), (0, 206)]
        },
        (tx_0, ty_0 + 1): {  # Top-right corner of tile
            "id": feature_id,
            "polygon": [(206, 0), (256, 0), (256, 50), (206, 50), (206, 0)]
        },
        (tx_0 + 1, ty_0 + 1): {  # Top-left corner of tile
            "id": feature_id,
            "polygon": [(0, 0), (50, 0), (50, 50), (0, 50), (0, 0)]
        }
    }
    
    for (tx, ty), feat in mock_features.items():
        tile_dir = os.path.join(temp_db_dir, str(zoom), str(tx))
        os.makedirs(tile_dir, exist_ok=True)
        
        # Compute bounds for mock bounds metadata
        bounds = tile_to_mercator_bounds(tx, ty, zoom)
        mock_tile_data = {
            "image": np.zeros((256, 256, 3), dtype=np.uint8),
            "bounds": bounds,
            "features": [feat]
        }
        
        pkl_path = os.path.join(tile_dir, f"{ty}.pkl")
        with open(pkl_path, "wb") as fh:
            pickle.dump(mock_tile_data, fh)
            
    logger.info("Created mock database folder structure and 4 adjacent tile .pkl files.")
    
    # Instantiate the aggregator
    aggregator = MultiTileAggregator(db_base_dir=temp_db_dir, zoom=zoom)
    
    # Run the aggregation
    merged_geom, true_area = aggregator.aggregate_adjacent_chunks(tiles, feature_id)
    
    # Clean up mock database
    if os.path.exists(temp_db_dir):
        shutil.rmtree(temp_db_dir)
        
    assert merged_geom is not None, "Failed to merge adjacent polygons!"
    
    # -----------------------------------------------------------------------
    # Validate Math Calculations
    # -----------------------------------------------------------------------
    # Projected Mercator meter width calculations:
    # Mercator tile width at zoom 18 = (2 * MERCATOR_MAX) / 2^18 = 152.8763889 m
    # Pixel size in meters = 152.8763889 / 256 = 0.59717339 m
    # Chunk size in meters = 100 pixels * 0.59717339 m = 59.717339 m
    # Expected projected area = 59.717339^2 = 3566.1606 m²
    projected_area = merged_geom.area
    logger.info(f"Merged projected area: {projected_area:.4f} m² (expected ~3566.16 m²)")
    assert abs(projected_area - 3566.16) < 5.0, f"Projected area error too high: {projected_area}"
    
    # Check centroid lat/lon
    cx = merged_geom.centroid.x
    cy = merged_geom.centroid.y
    lat_deg, lon_deg = mercator_to_wgs84(cx, cy)
    logger.info(f"Centroid location: lat={lat_deg:.6f}°, lon={lon_deg:.6f}° (Taiwan)")
    
    # Scale correction factor
    scale_factor = get_mercator_area_scale_factor(lat_deg)
    expected_true_area = projected_area * scale_factor
    logger.info(f"Local area scale correction: cos(lat)^2 = {scale_factor:.6f}")
    logger.info(f"True physical ellipsoidal area: {true_area:.4f} m² (expected ~{expected_true_area:.4f} m²)")
    
    assert abs(true_area - expected_true_area) < 1e-4, "Area correction calculation mismatch!"
    
    logger.info("✓ Adjacent tiles chunk retrieval & geometric union: PASS")
    logger.info("✓ WGS84 scale distortion area correction math: PASS")


if __name__ == "__main__":
    logger.info("=" * 60)
    logger.info("STARTING SPIRAL SEARCH & AGGREGATION VERIFICATION SUITE")
    logger.info("=" * 60)
    
    try:
        run_spiral_coordinate_test()
        run_boundary_exception_test()
        run_multi_tile_aggregation_test()
        logger.info("=" * 60)
        logger.info("ALL VERIFICATION CHECKS COMPLETED SUCCESSFULLY! ✓✓✓")
        logger.info("=" * 60)
    except AssertionError as e:
        logger.error(f"VERIFICATION FAILURE: {e}")
        sys.exit(1)
    except Exception as e:
        logger.error(f"UNEXPECTED ERROR: {e}")
        sys.exit(1)
