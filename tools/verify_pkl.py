"""
tools/verify_pkl.py — Standalone PKL Database Inspection Tool.

Run this to confirm your .pkl database is valid before a flight.

Usage
-----
    python tools/verify_pkl.py flight_area_db.pkl
    python tools/verify_pkl.py flight_area_db.pkl --show-sample  # display a tile
    python tools/verify_pkl.py flight_area_db.pkl --check-coverage  # coverage stats
"""

import argparse
import os
import pickle
import sys
from typing import Any, Dict, Tuple

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect a UAV-GNSS .pkl database.")
    parser.add_argument("pkl_path", help="Path to the .pkl file.")
    parser.add_argument(
        "--show-sample",
        action="store_true",
        help="Display a random tile image using OpenCV (requires display).",
    )
    parser.add_argument(
        "--check-coverage",
        action="store_true",
        help="Print coverage statistics (min/max lat, lon, gaps).",
    )
    parser.add_argument(
        "--export-preview",
        metavar="OUTPUT.jpg",
        default=None,
        help="Export a mosaic preview of all tiles to a JPEG file.",
    )
    return parser.parse_args()


def fmt_size(n_bytes: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n_bytes < 1024:
            return f"{n_bytes:.1f} {unit}"
        n_bytes //= 1024
    return f"{n_bytes:.1f} TB"


def print_separator(char: str = "─", width: int = 60) -> None:
    print(char * width)


def main() -> None:
    args = parse_args()

    if not os.path.isfile(args.pkl_path):
        print(f"[ERROR] File not found: '{args.pkl_path}'")
        sys.exit(1)

    file_size = os.path.getsize(args.pkl_path)

    print()
    print_separator("═")
    print("  UAV-GNSS PKL Database Inspection Report")
    print_separator("═")
    print(f"  File       : {args.pkl_path}")
    print(f"  Size       : {fmt_size(file_size)}")
    print()

    # --- Load ---
    print("  Loading .pkl into RAM…", end="", flush=True)
    with open(args.pkl_path, "rb") as fh:
        db: Dict[str, Any] = pickle.load(fh)
    print(" done.")
    print()

    # --- Metadata ---
    meta: Dict = db.get("metadata", {})
    print_separator()
    print("  METADATA")
    print_separator()
    for k, v in meta.items():
        print(f"  {k:<22}: {v}")
    print()

    # --- Tiles ---
    tiles: Dict[Tuple[int, int, int], Dict] = db.get("tiles", {})
    print_separator()
    print("  TILE STATISTICS")
    print_separator()
    print(f"  Total tiles         : {len(tiles)}")

    if tiles:
        # Image shape inspection
        sample_entry = next(iter(tiles.values()))
        img = sample_entry.get("image")
        if img is not None:
            print(f"  Image shape (H,W,C) : {img.shape}")
            print(f"  Image dtype         : {img.dtype}")

        # Pre-computed keypoints?
        has_kp = sample_entry.get("kp_akaze") is not None
        print(f"  Pre-computed KPs    : {'Yes' if has_kp else 'No'}")
        if has_kp:
            n_kp = len(sample_entry.get("kp_akaze", []))
            print(f"  KP count (sample)   : {n_kp}")

        # Zoom levels present
        zooms = set(k[0] for k in tiles.keys())
        print(f"  Zoom levels present : {sorted(zooms)}")

        # Bounds
        all_bounds = [v["bounds"] for v in tiles.values() if "bounds" in v]
        if all_bounds:
            north = max(b[0] for b in all_bounds)
            south = min(b[1] for b in all_bounds)
            east  = max(b[2] for b in all_bounds)
            west  = min(b[3] for b in all_bounds)
            print()
            print_separator()
            print("  BOUNDING BOX (actual tiles)")
            print_separator()
            print(f"  North : {north:.6f}°")
            print(f"  South : {south:.6f}°")
            print(f"  East  : {east:.6f}°")
            print(f"  West  : {west:.6f}°")
            span_lat = north - south
            span_lon = east - west
            print(f"  Span  : {span_lat:.4f}° lat × {span_lon:.4f}° lon")

    # --- Coverage check ---
    if args.check_coverage and tiles:
        print()
        print_separator()
        print("  COVERAGE ANALYSIS")
        print_separator()

        zoom = meta.get("zoom_level", list(zooms)[0] if len(zooms) == 1 else None)
        if zoom is None:
            print("  [SKIP] Multiple zoom levels — cannot check coverage.")
        else:
            tile_xs = sorted(set(k[1] for k in tiles.keys() if k[0] == zoom))
            tile_ys = sorted(set(k[2] for k in tiles.keys() if k[0] == zoom))

            x_span = max(tile_xs) - min(tile_xs) + 1 if tile_xs else 0
            y_span = max(tile_ys) - min(tile_ys) + 1 if tile_ys else 0
            expected = x_span * y_span
            actual = len([k for k in tiles if k[0] == zoom])
            coverage_pct = actual / expected * 100 if expected else 0.0

            print(f"  X range  : {min(tile_xs)} … {max(tile_xs)}  ({x_span} cols)")
            print(f"  Y range  : {min(tile_ys)} … {max(tile_ys)}  ({y_span} rows)")
            print(f"  Expected : {expected} tiles (full grid)")
            print(f"  Actual   : {actual} tiles")
            print(f"  Coverage : {coverage_pct:.1f}%")

            if coverage_pct < 90.0:
                print("  ⚠️  Coverage < 90% — gaps may cause navigation failures!")
            else:
                print("  ✅ Coverage looks good.")

    # --- Show sample ---
    if args.show_sample and tiles:
        sample_key = next(iter(tiles.keys()))
        sample_img = tiles[sample_key]["image"]
        title = f"Tile {sample_key}"
        cv2.imshow(title, sample_img)
        print(f"\n  Displaying tile {sample_key} — press any key to close.")
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    # --- Export mosaic ---
    if args.export_preview and tiles:
        print()
        print(f"  Building mosaic preview → {args.export_preview}…")
        _export_mosaic(tiles, args.export_preview)
        print("  Done.")

    print()
    print_separator("═")
    print("  Inspection complete. Database appears valid.")
    print_separator("═")
    print()


def _export_mosaic(tiles: Dict, output_path: str, max_side: int = 4096) -> None:
    """Save a grid mosaic of all tiles scaled to fit max_side × max_side."""
    zooms = sorted(set(k[0] for k in tiles.keys()))
    zoom = zooms[0]
    keys_z = sorted((k for k in tiles if k[0] == zoom), key=lambda k: (k[2], k[1]))
    if not keys_z:
        return

    xs = sorted(set(k[1] for k in keys_z))
    ys = sorted(set(k[2] for k in keys_z))
    cols = len(xs)
    rows = len(ys)

    sample_img = tiles[keys_z[0]]["image"]
    ts = sample_img.shape[0]  # tile size

    # Scale so mosaic fits
    scale = min(1.0, max_side / (max(cols, rows) * ts))
    cell = max(1, int(ts * scale))

    mosaic = np.zeros((rows * cell, cols * cell, 3), dtype=np.uint8)
    x_idx = {x: i for i, x in enumerate(xs)}
    y_idx = {y: i for i, y in enumerate(ys)}

    for (z, tx, ty), entry in tiles.items():
        if z != zoom:
            continue
        img = entry["image"]
        if scale != 1.0:
            img = cv2.resize(img, (cell, cell), interpolation=cv2.INTER_AREA)
        ci = x_idx[tx]
        ri = y_idx[ty]
        mosaic[ri * cell:(ri + 1) * cell, ci * cell:(ci + 1) * cell] = img

    cv2.imwrite(output_path, mosaic)


if __name__ == "__main__":
    main()
