#!/usr/bin/env python3
"""
Trim .mbtiles databases to contain ONLY zoom level 18 tiles.
Creates new clean files with _z18.mbtiles suffix.
"""
import os, sys, sqlite3, shutil

def trim_to_z18(src_path: str, dst_path: str):
    """Extract only zoom=18 tiles from src into a new clean mbtiles."""
    if os.path.exists(dst_path):
        os.remove(dst_path)

    print(f"\n{'='*60}")
    print(f"SOURCE : {src_path} ({os.path.getsize(src_path)/1e6:.1f} MB)")

    conn_src = sqlite3.connect(src_path)
    conn_dst = sqlite3.connect(dst_path)

    # Create destination schema
    conn_dst.execute("""
        CREATE TABLE tiles (
            zoom_level  INTEGER NOT NULL,
            tile_column INTEGER NOT NULL,
            tile_row    INTEGER NOT NULL,
            tile_data   BLOB    NOT NULL
        )
    """)
    conn_dst.execute("""
        CREATE TABLE metadata (
            name  TEXT NOT NULL,
            value TEXT NOT NULL
        )
    """)
    conn_dst.execute("CREATE UNIQUE INDEX tile_index ON tiles (zoom_level, tile_column, tile_row)")

    # Copy metadata
    try:
        rows = conn_src.execute("SELECT name, value FROM metadata").fetchall()
        for name, value in rows:
            conn_dst.execute("INSERT INTO metadata VALUES (?, ?)", (name, value))
    except:
        pass  # Some files may not have metadata table

    # Copy only zoom 18 tiles
    cursor = conn_src.execute(
        "SELECT zoom_level, tile_column, tile_row, tile_data FROM tiles WHERE zoom_level = 18"
    )
    count = 0
    batch = []
    for row in cursor:
        batch.append(row)
        if len(batch) >= 500:
            conn_dst.executemany("INSERT INTO tiles VALUES (?, ?, ?, ?)", batch)
            count += len(batch)
            batch = []
    if batch:
        conn_dst.executemany("INSERT INTO tiles VALUES (?, ?, ?, ?)", batch)
        count += len(batch)

    conn_dst.commit()

    # VACUUM to minimize file size
    conn_dst.execute("VACUUM")
    conn_dst.close()
    conn_src.close()

    dst_size = os.path.getsize(dst_path) / 1e6
    src_size = os.path.getsize(src_path) / 1e6
    saved = src_size - dst_size
    print(f"OUTPUT : {dst_path} ({dst_size:.1f} MB)")
    print(f"TILES  : {count} (zoom 18 only)")
    print(f"SAVED  : {saved:.1f} MB ({saved/src_size*100:.0f}% reduction)")
    print(f"{'='*60}")
    return count

if __name__ == "__main__":
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    jobs = [
        (os.path.join(base, "uav_vision_map.mbtiles"),
         os.path.join(base, "uav_vision_map_z18.mbtiles")),
        (os.path.join(base, "databases", "esri_sat.mbtiles"),
         os.path.join(base, "databases", "esri_sat_z18.mbtiles")),
        (os.path.join(base, "databases", "google_sat.mbtiles"),
         os.path.join(base, "databases", "google_sat_z18.mbtiles")),
    ]

    total_tiles = 0
    for src, dst in jobs:
        if os.path.exists(src):
            total_tiles += trim_to_z18(src, dst)
        else:
            print(f"SKIP: {src} (not found)")

    # OSM semantic is already z18-only
    osm = os.path.join(base, "osm_semantic.mbtiles")
    if os.path.exists(osm):
        print(f"\n✅ osm_semantic.mbtiles — already zoom-18 only, no trimming needed.")

    print(f"\n{'='*60}")
    print(f"TOTAL TILES EXTRACTED: {total_tiles}")
    print(f"{'='*60}")
    print(f"\nNext steps:")
    print(f"  1. Verify the new _z18.mbtiles files look correct")
    print(f"  2. Delete the old bloated originals + the duplicate uav_vision_map(1).mbtiles")
