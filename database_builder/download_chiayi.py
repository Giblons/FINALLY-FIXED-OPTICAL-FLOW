#!/usr/bin/env python3
"""
database_builder/download_chiayi.py — Offline Satellite Tile Downloader for Chiayi Flight Area.

Downloads zoom-18 satellite tiles covering the flight coordinates extracted from the SRT telemetry,
compiles them into a SQLite .mbtiles database with standard schema and optimized index.
"""

import argparse
import os
import re
import sys
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests
import mercantile

# Bounding box defaults (fallback if SRT file is not found)
# Center around Chiayi County Innovation R&D Center (23.451, 120.293)
DEFAULT_MIN_LAT = 23.440
DEFAULT_MAX_LAT = 23.470
DEFAULT_MIN_LON = 120.275
DEFAULT_MAX_LON = 120.305

# Tile source options
TILE_SOURCES = {
    "google": "https://mt1.google.com/vt/lyrs=s&x={x}&y={y}&z={z}",
    "esri": "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
}

DEFAULT_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/114.0.0.0 Safari/537.36"
}


def parse_srt_bbox(srt_path: str) -> tuple[float, float, float, float]:
    """Parse SRT telemetry to extract min/max lat/lon coordinates."""
    if not os.path.exists(srt_path):
        print(f"SRT telemetry file '{srt_path}' not found. Using default bounding box.")
        return DEFAULT_MIN_LAT, DEFAULT_MAX_LAT, DEFAULT_MIN_LON, DEFAULT_MAX_LON

    print(f"Parsing SRT telemetry file: '{srt_path}'...")
    lats = []
    lons = []
    
    with open(srt_path, "r", encoding="utf-8", errors="ignore") as f:
        content = f.read()

    # Match LAT and LON values
    lat_matches = re.findall(r"LAT\s+([\d.-]+)", content)
    lon_matches = re.findall(r"LON\s+([\d.-]+)", content)

    for lat_str, lon_str in zip(lat_matches, lon_matches):
        try:
            lat = float(lat_str)
            lon = float(lon_str)
            if 20.0 <= lat <= 26.0 and 118.0 <= lon <= 123.0:  # Taiwan sanity check
                lats.append(lat)
                lons.append(lon)
        except ValueError:
            continue

    if not lats or not lons:
        print("No valid coordinates found in SRT file. Using default bounding box.")
        return DEFAULT_MIN_LAT, DEFAULT_MAX_LAT, DEFAULT_MIN_LON, DEFAULT_MAX_LON

    # Add safety margin of 0.005 degrees (~550 meters) on each side
    margin = 0.005
    min_lat = min(lats) - margin
    max_lat = max(lats) + margin
    min_lon = min(lons) - margin
    max_lon = max(lons) + margin

    print(f"Parsed flight area bbox: LAT [{min_lat:.6f} to {max_lat:.6f}], LON [{min_lon:.6f} to {max_lon:.6f}]")
    return min_lat, max_lat, min_lon, max_lon


def download_tile(x: int, y: int, z: int, source_template: str, max_retries: int = 5) -> tuple[int, int, bytes | None]:
    """Download a single map tile with retry logic."""
    url = source_template.format(x=x, y=y, z=z)
    
    for attempt in range(max_retries):
        try:
            response = requests.get(url, headers=DEFAULT_HEADERS, timeout=10)
            if response.status_code == 200:
                return x, y, response.content
            elif response.status_code == 404:
                return x, y, None
            else:
                time.sleep(0.5 * (2 ** attempt))
        except Exception:
            time.sleep(0.5 * (2 ** attempt))
            
    return x, y, None


def main():
    parser = argparse.ArgumentParser(description="Download zoom-18 satellite tiles for Chiayi County.")
    parser.add_argument("--out", type=str, default="databases/chiayi.mbtiles", help="Output .mbtiles path")
    parser.add_argument("--srt", type=str, default="CHIAYI/20260610_153516_cam0.srt", help="Input SRT file path")
    parser.add_argument("--source", type=str, choices=["google", "esri"], default="google", help="Tile source provider")
    parser.add_argument("--threads", type=int, default=8, help="Number of concurrent download threads")
    args = parser.parse_args()

    # Ensure output directory exists
    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    # Get bounding box
    min_lat, max_lat, min_lon, max_lon = parse_srt_bbox(args.srt)

    # Determine tiles at zoom 18
    zoom = 18
    tiles = list(mercantile.tiles(min_lon, min_lat, max_lon, max_lat, [zoom]))
    total_tiles = len(tiles)
    print(f"Total tiles to download at zoom {zoom}: {total_tiles}")

    if total_tiles == 0:
        print("No tiles found in the specified bounding box. Exiting.")
        sys.exit(1)

    # Setup SQLite database
    print(f"Creating MBTiles database: '{args.out}'...")
    conn = sqlite3.connect(args.out)
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA synchronous = OFF;")
    
    conn.execute("""
        CREATE TABLE IF NOT EXISTS metadata (
            name TEXT,
            value TEXT
        );
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS tiles (
            zoom_level INTEGER,
            tile_column INTEGER,
            tile_row INTEGER,
            tile_data BLOB
        );
    """)
    conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS tile_index ON tiles (zoom_level, tile_column, tile_row);")

    # Insert metadata
    metadata = [
        ("name", "Chiayi Satellite Map"),
        ("type", "baselayer"),
        ("version", "1.1"),
        ("description", f"Satellite tiles from {args.source} covering Chiayi flight area"),
        ("format", "jpg"),
        ("bounds", f"{min_lon},{min_lat},{max_lon},{max_lat}")
    ]
    conn.executemany("INSERT OR REPLACE INTO metadata (name, value) VALUES (?, ?);", metadata)
    conn.commit()

    # Download tiles in parallel
    print(f"Downloading tiles using {args.threads} threads...")
    source_template = TILE_SOURCES[args.source]
    
    downloaded_count = 0
    failed_count = 0
    
    with ThreadPoolExecutor(max_workers=args.threads) as executor:
        futures = {
            executor.submit(download_tile, tile.x, tile.y, zoom, source_template): tile
            for tile in tiles
        }
        
        for future in as_completed(futures):
            tile = futures[future]
            try:
                x, y, data = future.result()
                if data is not None:
                    # Apply TMS Y-flip: tms_y = (2**zoom - 1) - slippy_y
                    tms_y = (2**zoom - 1) - y
                    conn.execute(
                        "INSERT OR REPLACE INTO tiles (zoom_level, tile_column, tile_row, tile_data) VALUES (?, ?, ?, ?);",
                        (zoom, x, tms_y, data)
                    )
                    downloaded_count += 1
                else:
                    failed_count += 1
            except Exception as e:
                print(f"Error downloading tile {tile.x}, {tile.y}: {e}")
                failed_count += 1

            # Commit periodically
            if (downloaded_count + failed_count) % 20 == 0:
                conn.commit()
                print(f"Progress: {downloaded_count + failed_count}/{total_tiles} (Downloaded: {downloaded_count}, Failed: {failed_count})")

    conn.commit()
    conn.close()
    
    print("\n══════════════════════════════════════════════════")
    print("DOWNLOAD COMPLETE")
    print("══════════════════════════════════════════════════")
    print(f"Database file : {args.out}")
    print(f"Zoom level    : {zoom}")
    print(f"Downloaded    : {downloaded_count} tiles")
    print(f"Failed        : {failed_count} tiles")
    print("══════════════════════════════════════════════════\n")


if __name__ == "__main__":
    main()
