"""
database_builder/tile_scraper.py — Multi-Source Satellite Tile Scraper.

Downloads satellite imagery tiles from multiple free tile servers (ESRI, Google,
Bing) for a given geographic bounding box and zoom level. Tiles are saved as
individual PNG files and can be compiled into a PKL database for fast loading.

Usage:
    python -m database_builder.tile_scraper \
        --bbox 23.67 120.32 23.77 120.42 \
        --zoom 18 \
        --source esri \
        --output databases/esri/

Supported sources:
    esri    — ESRI World Imagery (high quality, no API key)
    google  — Google Satellite (highest quality, may rate-limit)
    bing    — Bing Aerial (high quality, needs quadkey encoding)
"""

import argparse
import json
import logging
import math
import os
import struct
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

try:
    import requests
except ImportError:
    print("ERROR: 'requests' library is required. Install with: pip install requests")
    sys.exit(1)

# Add parent to path for imports
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from map_database.tile_math import lat_lon_to_tile, tile_bounds_lat_lon

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Tile server URL patterns
# ---------------------------------------------------------------------------

TILE_SOURCES: Dict[str, Dict] = {
    "esri": {
        "name": "ESRI World Imagery",
        "url": "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        "headers": {
            "User-Agent": "Mozilla/5.0 (X11; Linux x86_64; rv:115.0) Gecko/20100101 Firefox/115.0",
            "Referer": "https://www.arcgis.com/",
        },
        "max_zoom": 19,
        "delay": 0.05,  # seconds between requests
    },
    "google": {
        "name": "Google Satellite",
        "url": "https://mt{s}.google.com/vt/lyrs=s&x={x}&y={y}&z={z}",
        "headers": {
            "User-Agent": "Mozilla/5.0 (X11; Linux x86_64; rv:115.0) Gecko/20100101 Firefox/115.0",
        },
        "max_zoom": 20,
        "delay": 0.01,  # faster parallel download
        "servers": ["0", "1", "2", "3"],
    },
    "bing": {
        "name": "Bing Aerial",
        "url": "https://ecn.t{s}.tiles.virtualearth.net/tiles/a{q}.jpeg?g=587",
        "headers": {
            "User-Agent": "Mozilla/5.0 (X11; Linux x86_64; rv:115.0) Gecko/20100101 Firefox/115.0",
        },
        "max_zoom": 19,
        "delay": 0.05,
        "servers": ["0", "1", "2", "3"],
    },
}


# ---------------------------------------------------------------------------
# Bing quadkey helper
# ---------------------------------------------------------------------------

def tile_to_quadkey(tile_x: int, tile_y: int, zoom: int) -> str:
    """Convert tile coordinates to a Bing Maps quadkey string."""
    quadkey = []
    for i in range(zoom, 0, -1):
        digit = 0
        mask = 1 << (i - 1)
        if (tile_x & mask) != 0:
            digit += 1
        if (tile_y & mask) != 0:
            digit += 2
        quadkey.append(str(digit))
    return "".join(quadkey)


# ---------------------------------------------------------------------------
# Single tile downloader
# ---------------------------------------------------------------------------

def download_tile(
    source_id: str,
    tile_x: int,
    tile_y: int,
    zoom: int,
    output_dir: str,
    session: Optional[requests.Session] = None,
    retries: int = 3,
) -> Optional[str]:
    """
    Download a single tile and save it as a PNG file.

    Args:
        source_id: Key from TILE_SOURCES (e.g., "esri", "google").
        tile_x: Tile column index.
        tile_y: Tile row index.
        zoom: Zoom level.
        output_dir: Directory to save tiles.
        session: Reusable requests session.
        retries: Number of retry attempts.

    Returns:
        Path to saved file, or None on failure.
    """
    src = TILE_SOURCES[source_id]

    # Build URL
    url = src["url"]
    if "{s}" in url:
        servers = src.get("servers", ["0"])
        server = servers[(tile_x + tile_y) % len(servers)]
        url = url.replace("{s}", server)
    if "{q}" in url:
        quadkey = tile_to_quadkey(tile_x, tile_y, zoom)
        url = url.replace("{q}", quadkey)

    url = url.replace("{x}", str(tile_x))
    url = url.replace("{y}", str(tile_y))
    url = url.replace("{z}", str(zoom))

    # Output path
    tile_path = os.path.join(output_dir, f"{zoom}_{tile_x}_{tile_y}.png")
    if os.path.exists(tile_path):
        return tile_path  # Skip existing tiles

    sess = session or requests.Session()

    for attempt in range(retries):
        try:
            resp = sess.get(url, headers=src["headers"], timeout=15)
            if resp.status_code == 200 and len(resp.content) > 100:
                # Validate that it's a real image
                img_array = np.frombuffer(resp.content, dtype=np.uint8)
                img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
                if img is not None and img.shape[0] > 0:
                    cv2.imwrite(tile_path, img)
                    return tile_path
                else:
                    logger.warning("Tile (%d,%d) z=%d: invalid image data.", tile_x, tile_y, zoom)
            elif resp.status_code == 429:
                # Rate limited — back off
                wait = 2.0 * (attempt + 1)
                logger.warning("Rate limited on tile (%d,%d). Waiting %.1fs...", tile_x, tile_y, wait)
                time.sleep(wait)
            else:
                logger.debug(
                    "Tile (%d,%d) z=%d: HTTP %d (attempt %d/%d)",
                    tile_x, tile_y, zoom, resp.status_code, attempt + 1, retries,
                )
        except (requests.RequestException, Exception) as e:
            logger.debug("Tile (%d,%d) z=%d error: %s (attempt %d/%d)", tile_x, tile_y, zoom, e, attempt + 1, retries)
            time.sleep(0.5 * (attempt + 1))

    logger.warning("Failed to download tile (%d,%d) z=%d from %s after %d attempts.", tile_x, tile_y, zoom, source_id, retries)
    return None


# ---------------------------------------------------------------------------
# Batch tile downloader
# ---------------------------------------------------------------------------

def scrape_tiles(
    source_id: str,
    south: float,
    west: float,
    north: float,
    east: float,
    zoom: int,
    output_dir: str,
    max_workers: int = 4,
    progress_callback=None,
) -> Dict:
    """
    Download all tiles within a bounding box from a satellite tile source.

    Args:
        source_id: Key from TILE_SOURCES.
        south, west, north, east: Bounding box in decimal degrees.
        zoom: Zoom level.
        output_dir: Directory to save tiles.
        max_workers: Number of parallel download threads.
        progress_callback: Optional callback(completed, total, tile_path).

    Returns:
        Dict with scrape statistics.
    """
    src = TILE_SOURCES.get(source_id)
    if src is None:
        raise ValueError(f"Unknown source: {source_id}. Available: {list(TILE_SOURCES.keys())}")

    if zoom > src["max_zoom"]:
        logger.warning("Zoom %d exceeds max %d for %s. Clamping.", zoom, src["max_zoom"], source_id)
        zoom = src["max_zoom"]

    # Compute tile range
    tx1, ty1 = lat_lon_to_tile(north, west, zoom)
    tx2, ty2 = lat_lon_to_tile(south, east, zoom)
    
    min_tx = min(tx1, tx2)
    max_tx = max(tx1, tx2)
    min_ty = min(ty1, ty2)
    max_ty = max(ty1, ty2)

    total_tiles = (max_tx - min_tx + 1) * (max_ty - min_ty + 1)
    logger.info(
        "Scraping %s: %d tiles (%d×%d) at zoom %d for bbox [%.4f,%.4f → %.4f,%.4f]",
        src["name"], total_tiles,
        max_tx - min_tx + 1, max_ty - min_ty + 1,
        zoom, south, west, north, east,
    )

    os.makedirs(output_dir, exist_ok=True)

    # Build task list
    tasks: List[Tuple[int, int]] = []
    for ty in range(min_ty, max_ty + 1):
        for tx in range(min_tx, max_tx + 1):
            tasks.append((tx, ty))

    # Download with thread pool
    delay = src.get("delay", 0.05)
    completed = 0
    downloaded = 0
    skipped = 0
    failed = 0

    session = requests.Session()

    # Use sequential if delay is significant or parallel otherwise
    if delay >= 0.1 or max_workers <= 1:
        # Sequential with delay
        for tx, ty in tasks:
            result = download_tile(source_id, tx, ty, zoom, output_dir, session=session)
            completed += 1
            if result:
                if os.path.getsize(result) > 0:
                    downloaded += 1
                else:
                    skipped += 1
            else:
                failed += 1

            if progress_callback:
                progress_callback(completed, total_tiles, result)
            elif completed % 100 == 0 or completed == total_tiles:
                logger.info("  … %d / %d tiles (%d new, %d skipped, %d failed)",
                            completed, total_tiles, downloaded, skipped, failed)

            time.sleep(delay)
    else:
        # Parallel download
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_map = {}
            for tx, ty in tasks:
                future = executor.submit(download_tile, source_id, tx, ty, zoom, output_dir, None)
                future_map[future] = (tx, ty)
                time.sleep(delay)

            for future in as_completed(future_map):
                result = future.result()
                completed += 1
                if result:
                    downloaded += 1
                else:
                    failed += 1

                if progress_callback:
                    progress_callback(completed, total_tiles, result)
                elif completed % 100 == 0 or completed == total_tiles:
                    logger.info("  … %d / %d tiles (%d new, %d failed)",
                                completed, total_tiles, downloaded, failed)

    # Save metadata
    metadata = {
        "source": source_id,
        "source_name": src["name"],
        "zoom": zoom,
        "bbox": {"north": north, "south": south, "east": east, "west": west},
        "tile_range": {
            "min_tx": min_tx, "max_tx": max_tx,
            "min_ty": min_ty, "max_ty": max_ty,
        },
        "total_tiles": total_tiles,
        "downloaded": downloaded,
        "failed": failed,
        "scraped_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    meta_path = os.path.join(output_dir, "metadata.json")
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)

    logger.info(
        "Scrape complete: %d/%d tiles saved to %s (%d failed)",
        downloaded, total_tiles, output_dir, failed,
    )

    return metadata


# ---------------------------------------------------------------------------
# PKL database compiler
# ---------------------------------------------------------------------------

def compile_to_pkl(
    tile_dir: str,
    output_pkl: str,
    zoom: int,
) -> int:
    """
    Compile a directory of tile PNG files into a PKL database.

    Reads all files matching `{zoom}_{x}_{y}.png` and packs them
    into a dict-based PKL compatible with PklTileStore.

    Args:
        tile_dir: Directory containing tile PNG files.
        output_pkl: Output PKL file path.
        zoom: Zoom level.

    Returns:
        Number of tiles compiled.
    """
    import pickle

    tiles = {}
    count = 0

    for fname in sorted(os.listdir(tile_dir)):
        if not fname.endswith(".png"):
            continue
        parts = fname.replace(".png", "").split("_")
        if len(parts) != 3:
            continue
        try:
            z, tx, ty = int(parts[0]), int(parts[1]), int(parts[2])
        except ValueError:
            continue
        if z != zoom:
            continue

        img = cv2.imread(os.path.join(tile_dir, fname))
        if img is None:
            continue

        tiles[(z, tx, ty)] = {"image": img}
        count += 1
        if count % 500 == 0:
            logger.info("  … %d tiles loaded into PKL", count)

    # Compute bbox from tile keys
    if tiles:
        all_tx = [k[1] for k in tiles]
        all_ty = [k[2] for k in tiles]
        min_tx, max_tx = min(all_tx), max(all_tx)
        min_ty, max_ty = min(all_ty), max(all_ty)

        north, _ = tile_bounds_lat_lon(min_tx, min_ty, zoom)[:2]
        _, south = tile_bounds_lat_lon(max_tx, max_ty, zoom)[:2]
        _, _, east, _ = tile_bounds_lat_lon(max_tx, min_ty, zoom)
        _, _, _, west = tile_bounds_lat_lon(min_tx, max_ty, zoom)
    else:
        north = south = east = west = 0.0

    pkl_data = {
        "tiles": tiles,
        "metadata": {
            "zoom_level": zoom,
            "bbox": {"north": north, "south": south, "east": east, "west": west},
        }
    }

    os.makedirs(os.path.dirname(os.path.abspath(output_pkl)) or ".", exist_ok=True)
    with open(output_pkl, "wb") as f:
        pickle.dump(pkl_data, f, protocol=pickle.HIGHEST_PROTOCOL)

    size_mb = os.path.getsize(output_pkl) / (1024 * 1024)
    logger.info("PKL compiled: %d tiles → %s (%.1f MB)", count, output_pkl, size_mb)
    return count


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)-8s] %(name)-30s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    parser = argparse.ArgumentParser(
        description="Download satellite tiles from multiple sources.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Download ESRI tiles for competition area
  python -m database_builder.tile_scraper \\
      --bbox 23.67 120.32 23.77 120.42 \\
      --zoom 18 --source esri --output databases/esri/

  # Download Google tiles (slower, higher quality)
  python -m database_builder.tile_scraper \\
      --bbox 23.67 120.32 23.77 120.42 \\
      --zoom 18 --source google --output databases/google/

  # Compile downloaded tiles into a PKL database
  python -m database_builder.tile_scraper \\
      --compile databases/esri/ --output databases/esri_z18.pkl --zoom 18
        """,
    )
    parser.add_argument("--bbox", nargs=4, type=float, metavar=("S", "W", "N", "E"),
                        help="Bounding box: south west north east (decimal degrees)")
    parser.add_argument("--zoom", type=int, default=18, help="Zoom level (default: 18)")
    parser.add_argument("--source", choices=list(TILE_SOURCES.keys()), default="esri",
                        help="Tile source (default: esri)")
    parser.add_argument("--output", required=True, help="Output directory (scrape) or PKL file (compile)")
    parser.add_argument("--workers", type=int, default=4, help="Parallel download threads (default: 4)")
    parser.add_argument("--compile", metavar="TILE_DIR",
                        help="Compile a directory of tiles into a PKL database instead of scraping")
    parser.add_argument("--all-sources", action="store_true",
                        help="Download from ALL sources (esri + google + bing)")

    args = parser.parse_args()

    if args.compile:
        # Compile mode
        compile_to_pkl(args.compile, args.output, args.zoom)
        return

    if args.bbox is None:
        parser.error("--bbox is required for scraping (use --compile for PKL compilation)")

    south, west, north, east = args.bbox

    if args.all_sources:
        for source_id in TILE_SOURCES:
            source_dir = os.path.join(args.output, source_id)
            scrape_tiles(source_id, south, west, north, east, args.zoom, source_dir, args.workers)
            # Compile each to PKL
            pkl_path = os.path.join(args.output, f"{source_id}_z{args.zoom}.pkl")
            compile_to_pkl(source_dir, pkl_path, args.zoom)
    else:
        scrape_tiles(args.source, south, west, north, east, args.zoom, args.output, args.workers)


if __name__ == "__main__":
    main()
