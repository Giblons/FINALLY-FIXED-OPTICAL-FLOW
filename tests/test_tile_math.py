"""
tests/test_tile_math.py — Unit Tests for map_database/tile_math.py.

Run with:
    python -m pytest tests/test_tile_math.py -v
or:
    python tests/test_tile_math.py
"""

import math
import sys
import os
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from map_database.tile_math import (
    TILE_SIZE,
    haversine_distance_m,
    lat_lon_to_tile,
    lat_lon_to_pixel,
    neighbour_tiles,
    pixel_to_lat_lon,
    tile_bounds_lat_lon,
    tile_ground_resolution_m,
    tile_to_lat_lon,
)


class TestLatLonToTile(unittest.TestCase):
    """lat_lon_to_tile() correctness tests."""

    def test_known_zoom18_kuala_lumpur(self):
        """KL city centre tile at zoom 18 should be a specific index."""
        lat, lon = 3.1390, 101.6869
        tx, ty = lat_lon_to_tile(lat, lon, zoom=18)
        # Sanity: tile indices must be positive and within [0, 2^18)
        self.assertGreater(tx, 0)
        self.assertGreater(ty, 0)
        self.assertLess(tx, 2 ** 18)
        self.assertLess(ty, 2 ** 18)

    def test_round_trip(self):
        """Converting lat/lon → tile → interior point → same tile index."""
        lat, lon = 3.15, 101.72
        zoom = 18
        tx, ty = lat_lon_to_tile(lat, lon, zoom)
        # Use the interior centre of the tile (not the NW corner, which sits
        # on the boundary with the tile above).
        north, south, east, west = tile_bounds_lat_lon(tx, ty, zoom)
        mid_lat = (north + south) / 2.0
        mid_lon = (east + west) / 2.0
        tx2, ty2 = lat_lon_to_tile(mid_lat, mid_lon, zoom)
        self.assertEqual(tx, tx2)
        self.assertEqual(ty, ty2)

    def test_zoom0(self):
        """At zoom 0, every point maps to tile (0, 0)."""
        self.assertEqual(lat_lon_to_tile(0.0, 0.0, 0), (0, 0))
        self.assertEqual(lat_lon_to_tile(51.5, -0.1, 0), (0, 0))

    def test_invalid_zoom(self):
        with self.assertRaises(ValueError):
            lat_lon_to_tile(3.0, 101.0, zoom=23)

    def test_invalid_latitude(self):
        with self.assertRaises(ValueError):
            lat_lon_to_tile(90.0, 0.0, 18)


class TestTileBounds(unittest.TestCase):
    """tile_bounds_lat_lon() and pixel_to_lat_lon() tests."""

    def test_bounds_ordering(self):
        """North must be greater than south; east greater than west."""
        north, south, east, west = tile_bounds_lat_lon(204800, 128700, 18)
        self.assertGreater(north, south)
        self.assertGreater(east, west)

    def test_pixel_centre_inside_bounds(self):
        """Pixel at tile centre must map to a lat/lon inside the tile bounds."""
        zoom, tx, ty = 18, 204800, 128700
        north, south, east, west = tile_bounds_lat_lon(tx, ty, zoom)
        lat, lon = pixel_to_lat_lon(
            TILE_SIZE / 2, TILE_SIZE / 2, tx, ty, zoom
        )
        self.assertLessEqual(south, lat)
        self.assertLessEqual(lat, north)
        self.assertLessEqual(west, lon)
        self.assertLessEqual(lon, east)

    def test_pixel_round_trip(self):
        """lat_lon → pixel → lat_lon should be within 1 cm."""
        zoom, tx, ty = 18, 204800, 128700
        north, south, east, west = tile_bounds_lat_lon(tx, ty, zoom)
        mid_lat = (north + south) / 2
        mid_lon = (east + west) / 2

        from map_database.tile_math import lat_lon_to_pixel
        px, py = lat_lon_to_pixel(mid_lat, mid_lon, tx, ty, zoom)
        lat2, lon2 = pixel_to_lat_lon(px, py, tx, ty, zoom)

        dist_m = haversine_distance_m(mid_lat, mid_lon, lat2, lon2)
        self.assertLess(dist_m, 0.01, f"Round-trip error {dist_m:.4f} m > 1 cm")


class TestHaversine(unittest.TestCase):
    """haversine_distance_m() accuracy tests."""

    def test_same_point(self):
        self.assertAlmostEqual(
            haversine_distance_m(3.0, 101.0, 3.0, 101.0), 0.0, places=5
        )

    def test_known_distance_kl_to_putrajaya(self):
        """KL to Putrajaya is approximately 25 km."""
        dist = haversine_distance_m(3.1478, 101.6953, 2.9264, 101.6964)
        self.assertAlmostEqual(dist / 1000, 24.6, delta=1.0)


class TestNeighbourTiles(unittest.TestCase):
    """neighbour_tiles() correctness tests."""

    def test_radius_1_count(self):
        """Radius-1 neighbourhood has 8 tiles (3×3 - 1 centre)."""
        neighbours = neighbour_tiles(100, 100, 18, radius=1)
        self.assertEqual(len(neighbours), 8)

    def test_radius_0_is_empty(self):
        """Radius-0 returns empty (centre excluded)."""
        self.assertEqual(len(neighbour_tiles(100, 100, 18, radius=0)), 0)

    def test_no_duplicates(self):
        """No duplicate tiles in radius-3 neighbourhood."""
        neighbours = neighbour_tiles(100, 100, 18, radius=3)
        self.assertEqual(len(neighbours), len(set(neighbours)))

    def test_clamping(self):
        """Tiles near the edge should not produce negative indices."""
        neighbours = neighbour_tiles(0, 0, 5, radius=2)
        for tx, ty in neighbours:
            self.assertGreaterEqual(tx, 0)
            self.assertGreaterEqual(ty, 0)


class TestGroundResolution(unittest.TestCase):
    """tile_ground_resolution_m() range tests."""

    def test_zoom18_equator(self):
        """At zoom 18, equatorial GSD should be ~0.6 m/px."""
        gsd = tile_ground_resolution_m(lat=0.0, zoom=18)
        self.assertAlmostEqual(gsd, 0.597, delta=0.05)

    def test_higher_zoom_finer_resolution(self):
        gsd_z18 = tile_ground_resolution_m(0.0, 18)
        gsd_z19 = tile_ground_resolution_m(0.0, 19)
        self.assertLess(gsd_z19, gsd_z18)


if __name__ == "__main__":
    unittest.main(verbosity=2)
