"""
tools/mbtiles_to_pkl.py — Offline MBTiles → PKL Database Converter.

Run this ONCE on a PC (not on the SBC) to convert your satellite map
.mbtiles file into a .pkl file with pre-decoded NumPy BGR arrays.

The .pkl file is the ONLY database format used at runtime.
Zero SQL. Zero JPEG decoding during flight.

Usage
-----
    python tools/mbtiles_to_pkl.py \\
        --input  source_map.mbtiles \\
        --output flight_area_db.pkl \\
        --zoom   18 \\
        --bbox   "north=3.2,south=3.0,east=101.8,west=101.5"

Optional flags
--------------
    --precompute-kp   Pre-compute AKAZE keypoints into the .pkl (increases
                      file size but speeds up the first flight startup).
    --tile-size       Override assumed tile pixel size (default 256).
    --workers         Number of parallel decode threads (default: CPU count).
"""

import argparse
import logging
import os
import pickle
import sqlite3
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

# Allow running from project root without installing the package
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from map_database.tile_math import tile_bounds_lat_lon

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("mbtiles_to_pkl")

# ---------------------------------------------------------------------------
# Argument Parsing
# ---------------------------------------------------------------------------

def parse_bbox(bbox_str: str) -> Dict[str, float]:
    """
    Parse a bbox string into a dict with keys north/south/east/west.

    Args:
        bbox_str: e.g. "north=3.2,south=3.0,east=101.8,west=101.5"

    Returns:
        Dict {"north": 3.2, "south": 3.0, "east": 101.8, "west": 101.5}
    """
    result: Dict[str, float] = {}
    for part in bbox_str.split(","):
        key, _, val = part.strip().partition("=")
        result[key.strip()] = float(val.strip())
    required = {"north", "south", "east", "west"}
    missing = required - result.keys()
    if missing:
        raise ValueError(f"bbox string missing keys: {missing}")
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert .mbtiles → .pkl (pre-decoded NumPy arrays)."
    )
    parser.add_argument(
        "--input", "-i", required=True, help="Path to source .mbtiles file."
    )
    parser.add_argument(
        "--output", "-o", required=True, help="Path for output .pkl file."
    )
    parser.add_argument(
        "--zoom", "-z", type=int, default=18,
        help="Zoom level to extract (default: 18)."
    )
    parser.add_argument(
        "--bbox", "-b", default=None,
        help=(
            'Optional bounding box filter: '
            '"north=3.2,south=3.0,east=101.8,west=101.5"'
        ),
    )
    parser.add_argument(
        "--precompute-kp", action="store_true",
        help="Pre-compute AKAZE keypoints and store them in the .pkl."
    )
    parser.add_argument(
        "--tile-size", type=int, default=256,
        help="Assumed tile pixel size (default: 256)."
    )
    parser.add_argument(
        "--workers", type=int, default=None,
        help="Number of parallel decode threads (default: CPU count)."
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# MBTiles Helpers
# ---------------------------------------------------------------------------

def open_mbtiles(path: str) -> sqlite3.Connection:
    """Open an MBTiles SQLite file in read-only mode."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"MBTiles file not found: '{path}'")
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def get_mbtiles_metadata(conn: sqlite3.Connection) -> Dict[str, str]:
    """Read all rows from the metadata table."""
    cursor = conn.execute("SELECT name, value FROM metadata;")
    return {row["name"]: row["value"] for row in cursor.fetchall()}


def query_tiles(
    conn: sqlite3.Connection,
    zoom: int,
    bbox: Optional[Dict[str, float]] = None,
) -> list[Tuple[int, int, int, bytes]]:
    """
    Fetch tile rows from MBTiles, optionally filtering by a bounding box.

    MBTiles uses TMS y-axis convention (y=0 at south pole).
    This function converts to XYZ convention (y=0 at north pole).

    Args:
        conn:  Open SQLite connection.
        zoom:  Zoom level.
        bbox:  Optional dict with north/south/east/west keys.

    Returns:
        List of (zoom, tile_x, tile_y_xyz, tile_data_bytes).
    """
    n_tiles = int(2 ** zoom)

    if bbox is not None:
        from map_database.tile_math import lat_lon_to_tile
        tx_min, ty_min = lat_lon_to_tile(bbox["north"], bbox["west"], zoom)
        tx_max, ty_max = lat_lon_to_tile(bbox["south"], bbox["east"], zoom)
        # ty_max > ty_min because Y increases southward in XYZ
        ty_tms_min = n_tiles - 1 - ty_max  # convert to TMS
        ty_tms_max = n_tiles - 1 - ty_min

        sql = (
            "SELECT zoom_level, tile_column, tile_row, tile_data "
            "FROM tiles "
            "WHERE zoom_level = ? "
            "  AND tile_column BETWEEN ? AND ? "
            "  AND tile_row    BETWEEN ? AND ?;"
        )
        rows = conn.execute(
            sql, (zoom, tx_min, tx_max, ty_tms_min, ty_tms_max)
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT zoom_level, tile_column, tile_row, tile_data "
            "FROM tiles WHERE zoom_level = ?;",
            (zoom,),
        ).fetchall()

    result = []
    for row in rows:
        z = row["zoom_level"]
        tx = row["tile_column"]
        ty_tms = row["tile_row"]
        ty_xyz = n_tiles - 1 - ty_tms  # TMS → XYZ
        result.append((z, tx, ty_xyz, bytes(row["tile_data"])))

    return result


# ---------------------------------------------------------------------------
# Tile Decoding
# ---------------------------------------------------------------------------

_lock_counter = threading.Lock()
_decoded_count = 0


def decode_tile(
    args: Tuple[int, int, int, bytes, int, bool]
) -> Optional[Tuple[Tuple[int, int, int], Dict]]:
    """
    Decode a single tile blob from JPEG/PNG bytes to a BGR NumPy array.

    Args:
        args: (zoom, tile_x, tile_y, blob, tile_size, precompute_kp)

    Returns:
        ((zoom, tile_x, tile_y), tile_dict) or None on error.
    """
    global _decoded_count

    zoom, tile_x, tile_y, blob, tile_size, precompute_kp = args

    buf = np.frombuffer(blob, dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)  # BGR, uint8

    if img is None:
        logger.warning("Failed to decode tile (%d, %d, %d) — skipping.", zoom, tile_x, tile_y)
        return None

    # Resize to uniform tile_size if needed
    if img.shape[0] != tile_size or img.shape[1] != tile_size:
        img = cv2.resize(img, (tile_size, tile_size), interpolation=cv2.INTER_AREA)

    bounds = tile_bounds_lat_lon(tile_x, tile_y, zoom)  # (north, south, east, west)

    entry: Dict = {
        "image": img,
        "bounds": bounds,
        "kp_akaze": None,
        "desc_akaze": None,
    }

    if precompute_kp:
        akaze = cv2.AKAZE_create()
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        kp, desc = akaze.detectAndCompute(gray, None)
        entry["kp_akaze"] = kp
        entry["desc_akaze"] = desc

    with _lock_counter:
        _decoded_count += 1

    return (zoom, tile_x, tile_y), entry


# ---------------------------------------------------------------------------
# Main Converter
# ---------------------------------------------------------------------------

def convert(args: argparse.Namespace) -> None:
    """Run the full conversion pipeline."""
    t_start = time.monotonic()

    # --- Open source ---
    logger.info("Opening MBTiles: %s", args.input)
    conn = open_mbtiles(args.input)
    meta = get_mbtiles_metadata(conn)
    tile_format = meta.get("format", "jpg")
    logger.info("MBTiles format: %s", tile_format)

    # --- Parse bbox ---
    bbox: Optional[Dict[str, float]] = None
    if args.bbox:
        bbox = parse_bbox(args.bbox)
        logger.info(
            "BBox filter: N=%.6f S=%.6f E=%.6f W=%.6f",
            bbox["north"], bbox["south"], bbox["east"], bbox["west"],
        )

    # --- Fetch tile list ---
    logger.info("Querying tiles at zoom=%d…", args.zoom)
    raw_tiles = query_tiles(conn, args.zoom, bbox)
    conn.close()
    total = len(raw_tiles)
    logger.info("Found %d tiles to decode.", total)

    if total == 0:
        logger.error("No tiles found. Check zoom level and bbox.")
        sys.exit(1)

    # --- Parallel decode ---
    workers = args.workers or min(os.cpu_count() or 4, 8)
    logger.info("Decoding with %d worker threads…", workers)

    decode_args = [
        (z, tx, ty, blob, args.tile_size, args.precompute_kp)
        for z, tx, ty, blob in raw_tiles
    ]

    tiles_dict: Dict[Tuple[int, int, int], Dict] = {}
    failed = 0

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(decode_tile, a): a for a in decode_args}
        for i, future in enumerate(as_completed(futures), start=1):
            result = future.result()
            if result is None:
                failed += 1
            else:
                key, entry = result
                tiles_dict[key] = entry

            if i % max(1, total // 20) == 0 or i == total:
                pct = i / total * 100
                logger.info("  Progress: %d/%d (%.0f%%)   failures: %d", i, total, pct, failed)

    # --- Build bbox from actual tiles ---
    actual_bbox = {
        "north": max(v["bounds"][0] for v in tiles_dict.values()),
        "south": min(v["bounds"][1] for v in tiles_dict.values()),
        "east":  max(v["bounds"][2] for v in tiles_dict.values()),
        "west":  min(v["bounds"][3] for v in tiles_dict.values()),
    }

    # --- Assemble output ---
    database = {
        "metadata": {
            "zoom_level": args.zoom,
            "tile_count": len(tiles_dict),
            "bbox": actual_bbox,
            "format": tile_format,
            "tile_size": args.tile_size,
            "precomputed_kp": args.precompute_kp,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "source": os.path.basename(args.input),
        },
        "tiles": tiles_dict,
    }

    # --- Save .pkl ---
    logger.info("Writing .pkl to: %s", args.output)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "wb") as fh:
        pickle.dump(database, fh, protocol=pickle.HIGHEST_PROTOCOL)

    size_mb = os.path.getsize(args.output) / 1024 ** 2
    elapsed = time.monotonic() - t_start

    logger.info("=" * 60)
    logger.info("Conversion complete!")
    logger.info("  Tiles decoded  : %d  (failed: %d)", len(tiles_dict), failed)
    logger.info("  Output file    : %s  (%.1f MB)", args.output, size_mb)
    logger.info("  Elapsed        : %.1f s", elapsed)
    logger.info("  Actual bbox    : N=%.6f S=%.6f E=%.6f W=%.6f",
                actual_bbox["north"], actual_bbox["south"],
                actual_bbox["east"], actual_bbox["west"])
    logger.info("=" * 60)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    convert(parse_args())
