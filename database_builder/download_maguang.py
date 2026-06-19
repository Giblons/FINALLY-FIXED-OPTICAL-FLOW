#!/usr/bin/env python3
"""
database_builder/download_maguang.py — Multi-Source Satellite Tile Downloader for Maguang Flight Area.

Downloads zoom-18 satellite tiles from 4 sources (Google, ESRI, OpenStreetMap, Microsoft Bing)
covering a 2km radius around the Maguang flight test center (23.724337°N, 120.374476°E).
All tiles are compiled into a single maguang.mbtiles database with per-source layers.

Usage:
    python database_builder/download_maguang.py
    python database_builder/download_maguang.py --threads 12
    python database_builder/download_maguang.py --source google          # single source only
    python database_builder/download_maguang.py --out databases/custom.mbtiles
"""

import argparse
import math
import os
import sqlite3
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

try:
    import requests
except ImportError:
    print("ERROR: 'requests' library required. Install with: pip install requests")
    sys.exit(1)

try:
    import mercantile
except ImportError:
    print("ERROR: 'mercantile' library required. Install with: pip install mercantile")
    sys.exit(1)

# ── CENTER & AREA ────────────────────────────────────────────────────────────
CENTER_LAT = 23.724337
CENTER_LON = 120.374476
RADIUS_KM  = 2.0
ZOOM_LEVEL = 18

# ── TILE SOURCES ─────────────────────────────────────────────────────────────
# Each source uses slippy-map {x}/{y}/{z} convention (Y=0 at north pole).
# The {s} placeholder is rotated across sub-servers to spread load.

TILE_SOURCES = {
    "google": {
        "name": "Google Satellite",
        "url": "https://mt{s}.google.com/vt/lyrs=s&x={x}&y={y}&z={z}",
        "servers": ["0", "1", "2", "3"],
        "delay": 0.01,
    },
    "esri": {
        "name": "ESRI World Imagery",
        "url": "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        "servers": None,
        "delay": 0.05,
    },
    "osm": {
        "name": "OpenStreetMap",
        "url": "https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png",
        "servers": ["a", "b", "c"],
        "delay": 0.10,  # OSM enforces strict rate limits
    },
    "microsoft": {
        "name": "Microsoft Bing Aerial",
        "url": "https://ecn.t{s}.tiles.virtualearth.net/tiles/a{q}.jpeg?g=587",
        "servers": ["0", "1", "2", "3"],
        "delay": 0.05,
    },
}

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64; rv:115.0) "
        "Gecko/20100101 Firefox/115.0"
    ),
    "Accept": "image/webp,image/apng,image/*,*/*;q=0.8",
}


# ── HELPERS ──────────────────────────────────────────────────────────────────

def radius_to_bbox(lat: float, lon: float, radius_km: float):
    """Convert center + radius to (min_lat, max_lat, min_lon, max_lon)."""
    # 1 degree of latitude  ≈ 111.32 km
    # 1 degree of longitude ≈ 111.32 km * cos(lat)
    d_lat = radius_km / 111.32
    d_lon = radius_km / (111.32 * math.cos(math.radians(lat)))
    return (lat - d_lat, lat + d_lat, lon - d_lon, lon + d_lon)


def tile_to_quadkey(tx: int, ty: int, zoom: int) -> str:
    """Convert slippy tile (x, y, z) to a Bing Maps quadkey string."""
    quadkey = []
    for i in range(zoom, 0, -1):
        digit = 0
        mask = 1 << (i - 1)
        if (tx & mask) != 0:
            digit += 1
        if (ty & mask) != 0:
            digit += 2
        quadkey.append(str(digit))
    return "".join(quadkey)


def build_url(source_id: str, src: dict, x: int, y: int, z: int) -> str:
    """Build the download URL for a given tile + source."""
    url = src["url"]

    # Sub-server rotation
    if "{s}" in url and src.get("servers"):
        servers = src["servers"]
        server = servers[(x + y) % len(servers)]
        url = url.replace("{s}", server)

    # Bing quadkey
    if "{q}" in url:
        url = url.replace("{q}", tile_to_quadkey(x, y, z))

    return url.replace("{x}", str(x)).replace("{y}", str(y)).replace("{z}", str(z))


def download_tile(
    source_id: str, src: dict,
    x: int, y: int, z: int,
    max_retries: int = 5,
) -> tuple:
    """Download a single tile. Returns (source_id, x, y, bytes|None)."""
    url = build_url(source_id, src, x, y, z)

    for attempt in range(max_retries):
        try:
            resp = requests.get(url, headers=DEFAULT_HEADERS, timeout=15)
            if resp.status_code == 200 and len(resp.content) > 100:
                return (source_id, x, y, resp.content)
            elif resp.status_code == 404:
                return (source_id, x, y, None)
            elif resp.status_code == 429:
                time.sleep(2.0 * (attempt + 1))
            else:
                time.sleep(0.5 * (2 ** attempt))
        except Exception:
            time.sleep(0.5 * (2 ** attempt))

    return (source_id, x, y, None)


# ── MBTILES SETUP ────────────────────────────────────────────────────────────

def create_mbtiles(db_path: str, bbox: tuple, sources: list[str]):
    """Create (or reset) the .mbtiles database with extended schema."""
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA synchronous = OFF;")

    conn.execute("""
        CREATE TABLE IF NOT EXISTS metadata (
            name  TEXT,
            value TEXT
        );
    """)

    # Extended schema: source_id column so all 4 layers coexist
    conn.execute("""
        CREATE TABLE IF NOT EXISTS tiles (
            zoom_level  INTEGER,
            tile_column INTEGER,
            tile_row    INTEGER,
            tile_data   BLOB,
            source_id   TEXT DEFAULT 'google'
        );
    """)
    conn.execute("""
        CREATE UNIQUE INDEX IF NOT EXISTS tile_index
        ON tiles (zoom_level, tile_column, tile_row, source_id);
    """)

    min_lat, max_lat, min_lon, max_lon = bbox
    source_names = ", ".join(TILE_SOURCES[s]["name"] for s in sources)
    metadata = [
        ("name", "Maguang Flight Test Area"),
        ("type", "baselayer"),
        ("version", "1.0"),
        ("description", f"Multi-source satellite tiles: {source_names}"),
        ("format", "jpg"),
        ("bounds", f"{min_lon},{min_lat},{max_lon},{max_lat}"),
        ("center", f"{CENTER_LON},{CENTER_LAT},{ZOOM_LEVEL}"),
        ("minzoom", str(ZOOM_LEVEL)),
        ("maxzoom", str(ZOOM_LEVEL)),
    ]
    conn.executemany("INSERT OR REPLACE INTO metadata (name, value) VALUES (?, ?);", metadata)
    conn.commit()
    return conn


# ── MAIN ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Download zoom-18 satellite tiles for Maguang flight test area (2km radius)."
    )
    parser.add_argument(
        "--out", type=str, default="databases/maguang.mbtiles",
        help="Output .mbtiles path (default: databases/maguang.mbtiles)",
    )
    parser.add_argument(
        "--source", type=str, choices=list(TILE_SOURCES.keys()), default=None,
        help="Download a single source only. Omit to download ALL 4 sources.",
    )
    parser.add_argument(
        "--threads", type=int, default=8,
        help="Concurrent download threads per source (default: 8)",
    )
    args = parser.parse_args()

    # Which sources to download
    sources = [args.source] if args.source else list(TILE_SOURCES.keys())

    # Compute bounding box
    bbox = radius_to_bbox(CENTER_LAT, CENTER_LON, RADIUS_KM)
    min_lat, max_lat, min_lon, max_lon = bbox

    # Enumerate tiles
    tiles = list(mercantile.tiles(min_lon, min_lat, max_lon, max_lat, [ZOOM_LEVEL]))
    total_tiles = len(tiles)

    print("══════════════════════════════════════════════════")
    print("MAGUANG TILE DOWNLOAD — MULTI-SOURCE")
    print("══════════════════════════════════════════════════")
    print(f"  Center     : {CENTER_LAT:.6f}°N, {CENTER_LON:.6f}°E")
    print(f"  Radius     : {RADIUS_KM} km")
    print(f"  Zoom       : {ZOOM_LEVEL}")
    print(f"  Bbox       : LAT [{min_lat:.6f} to {max_lat:.6f}]")
    print(f"               LON [{min_lon:.6f} to {max_lon:.6f}]")
    print(f"  Tiles/src  : {total_tiles}")
    print(f"  Sources    : {', '.join(sources)}")
    print(f"  Total DL   : {total_tiles * len(sources)} tiles")
    print(f"  Output     : {args.out}")
    print("══════════════════════════════════════════════════\n")

    if total_tiles == 0:
        print("ERROR: No tiles found in bounding box. Check coordinates.")
        sys.exit(1)

    # Ensure output directory exists
    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    # Create database
    conn = create_mbtiles(args.out, bbox, sources)

    grand_downloaded = 0
    grand_failed = 0

    for source_id in sources:
        src = TILE_SOURCES[source_id]
        delay = src["delay"]
        print(f"\n── [{source_id.upper()}] {src['name']} ──")

        downloaded = 0
        failed = 0

        with ThreadPoolExecutor(max_workers=args.threads) as executor:
            futures = {}
            for tile in tiles:
                future = executor.submit(
                    download_tile, source_id, src,
                    tile.x, tile.y, ZOOM_LEVEL,
                )
                futures[future] = tile
                time.sleep(delay)

            for future in as_completed(futures):
                try:
                    sid, x, y, data = future.result()
                    if data is not None:
                        # TMS Y-flip: tms_y = (2^zoom - 1) - slippy_y
                        tms_y = (2 ** ZOOM_LEVEL - 1) - y
                        conn.execute(
                            "INSERT OR REPLACE INTO tiles "
                            "(zoom_level, tile_column, tile_row, tile_data, source_id) "
                            "VALUES (?, ?, ?, ?, ?);",
                            (ZOOM_LEVEL, x, tms_y, data, sid),
                        )
                        downloaded += 1
                    else:
                        failed += 1
                except Exception as e:
                    print(f"  ERROR: {e}")
                    failed += 1

                done = downloaded + failed
                if done % 50 == 0 or done == total_tiles:
                    pct = 100.0 * done / total_tiles
                    print(f"  [{source_id.upper()}] {done}/{total_tiles}  "
                          f"({pct:.0f}%)  ok={downloaded}  fail={failed}")

            conn.commit()

        grand_downloaded += downloaded
        grand_failed += failed
        print(f"  [{source_id.upper()}] Done — {downloaded} downloaded, {failed} failed")

    conn.close()

    # Final report
    file_size_mb = os.path.getsize(args.out) / (1024 * 1024)
    print("\n══════════════════════════════════════════════════")
    print("DOWNLOAD COMPLETE")
    print("══════════════════════════════════════════════════")
    print(f"  Database    : {args.out}  ({file_size_mb:.1f} MB)")
    print(f"  Zoom level  : {ZOOM_LEVEL}")
    print(f"  Sources     : {len(sources)}")
    print(f"  Downloaded  : {grand_downloaded} tiles")
    print(f"  Failed      : {grand_failed} tiles")
    print("══════════════════════════════════════════════════\n")


if __name__ == "__main__":
    main()
