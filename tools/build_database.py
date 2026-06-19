#!/usr/bin/env python3
"""
tools/build_database.py — 4-Database Builder for UAV GNSS-Denied Navigation.

Outputs 4 independent PKL databases:
  1. google_z18.pkl     — Google Satellite imagery
  2. esri_z18.pkl       — ESRI World Imagery
  3. osm_vectors_z18.pkl    — OpenStreetMap vectors rendered as tile images
  4. overture_z18.pkl   — Overture Maps vectors rendered as tile images

Usage:
    cd /home/rizky/SYNCTHING/Python/gnss-competition-2026/rizky-program/UAV-GNSS
    python3 tools/build_database.py
    python3 tools/build_database.py --lat 23.724404 --lon 120.374441 --radius 5.0
"""

import argparse, math, os, pickle, random, sqlite3, sys, time
from pathlib import Path

import cv2, mercantile, numpy as np, requests
from tqdm import tqdm

PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
sys.path.insert(0, PROJECT_ROOT)
from map_database.tile_math import tile_bounds_lat_lon, lat_lon_to_pixel

# ── Defaults ──────────────────────────────────────────────────────────────────
LATITUDE, LONGITUDE, RADIUS_KM = 23.724404, 120.374441, 5.0
MIN_ZOOM, MAX_ZOOM = 16, 18

TILE_SOURCES = {
    "google": {
        "name": "Google Satellite",
        "url": "https://mt{s}.google.com/vt/lyrs=s&x={x}&y={y}&z={z}",
        "servers": ["0","1","2","3"], "delay": 0.05,
    },
    "esri": {
        "name": "ESRI World Imagery",
        "url": "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        "servers": None, "delay": 0.05,
    },
}

HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64; rv:128.0) Gecko/20100101 Firefox/128.0",
    "Referer": "https://www.google.com/maps",
}

# Semantic mask colors (BGR)
COLOR_ROAD     = (128, 128, 128)
COLOR_BUILDING = (0,   0,   255)
COLOR_FARMLAND = (0,   255, 0  )
COLOR_WATER    = (255, 128, 0  )
COLOR_BG       = (30,  30,  30 )   # dark background for vector tiles


# ── Bounding box ──────────────────────────────────────────────────────────────
def bbox_from_center(lat, lon, radius_km):
    d_lat = radius_km / 111.32
    d_lon = radius_km / (111.32 * math.cos(math.radians(lat)))
    return {"north": lat+d_lat, "south": lat-d_lat,
            "east":  lon+d_lon, "west":  lon-d_lon}


# ── MBTiles helpers ───────────────────────────────────────────────────────────
def init_mbtiles(path):
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("CREATE TABLE IF NOT EXISTS metadata (name TEXT PRIMARY KEY, value TEXT);")
    conn.execute("CREATE TABLE IF NOT EXISTS tiles (zoom_level INTEGER, tile_column INTEGER, tile_row INTEGER, tile_data BLOB, PRIMARY KEY (zoom_level, tile_column, tile_row));")
    conn.commit()
    return conn


def tile_exists(conn, z, x, y_tms):
    return conn.execute(
        "SELECT 1 FROM tiles WHERE zoom_level=? AND tile_column=? AND tile_row=? LIMIT 1",
        (z, x, y_tms)).fetchone() is not None


# ── Phase 1: Satellite Downloader ─────────────────────────────────────────────
def download_satellite(conn, bbox, source_id, min_zoom, max_zoom):
    src = TILE_SOURCES[source_id]
    session = requests.Session(); session.headers.update(HEADERS)
    w, s, e, n = bbox["west"], bbox["south"], bbox["east"], bbox["north"]
    all_tiles = list(mercantile.tiles(w, s, e, n, zooms=range(min_zoom, max_zoom+1)))
    print(f"\n  [{src['name']}] {len(all_tiles)} tiles (zoom {min_zoom}–{max_zoom})")

    downloaded, skipped, failed = 0, 0, 0
    for tile in tqdm(all_tiles, desc=f"  {source_id}", unit="tile"):
        x, y, z = tile.x, tile.y, tile.z
        y_tms = (1 << z) - 1 - y
        if tile_exists(conn, z, x, y_tms):
            skipped += 1; continue

        url = src["url"]
        if src["servers"]:
            url = url.replace("{s}", random.choice(src["servers"]))
        url = url.replace("{x}", str(x)).replace("{y}", str(y)).replace("{z}", str(z))

        img_data = None
        for attempt in range(3):
            try:
                resp = session.get(url, timeout=15)
                if resp.status_code == 200 and len(resp.content) > 100:
                    img_data = resp.content; break
                elif resp.status_code == 429:
                    time.sleep(2.0 * (attempt+1))
            except requests.RequestException:
                time.sleep(1.0 * (attempt+1))

        if img_data:
            conn.execute("INSERT OR REPLACE INTO tiles VALUES (?,?,?,?)",
                         (z, x, y_tms, img_data))
            downloaded += 1
            if downloaded % 100 == 0: conn.commit()
        else:
            failed += 1
        time.sleep(src["delay"])

    conn.commit()
    print(f"  → {downloaded} new, {skipped} cached, {failed} failed")


# ── Phase 2a: OSM Vector Download ─────────────────────────────────────────────
def download_osm(bbox):
    try:
        import osmnx as ox
    except ImportError:
        print("  WARNING: osmnx not installed — skipping OSM"); return None, None, None
    n, s, e, w = bbox["north"], bbox["south"], bbox["east"], bbox["west"]
    print("\n  [OpenStreetMap] Downloading vectors...")
    roads = buildings = landuse = None
    try:
        print("    → Roads...", end=" ", flush=True)
        G = ox.graph_from_bbox(bbox=(w, s, e, n), network_type="all")
        roads = ox.graph_to_gdfs(G, nodes=False, edges=True)
        print(f"✓ ({len(roads)} edges)")
    except Exception as ex: print(f"✗ ({ex})")
    try:
        print("    → Buildings...", end=" ", flush=True)
        buildings = ox.features_from_bbox(bbox=(w, s, e, n), tags={"building": True})
        print(f"✓ ({len(buildings)})")
    except Exception as ex: print(f"✗ ({ex})")
    try:
        print("    → Landuse...", end=" ", flush=True)
        landuse = ox.features_from_bbox(
            bbox=(w, s, e, n),
            tags={"landuse": ["farmland","forest","meadow","orchard","grass","vineyard"]})
        print(f"✓ ({len(landuse)})")
    except Exception as ex: print(f"✗ ({ex})")
    return roads, buildings, landuse


# ── Phase 2b: Overture Maps Download ─────────────────────────────────────────
def download_overture(bbox):
    try:
        import overturemaps
        import geopandas as gpd
    except ImportError:
        print("  WARNING: overturemaps not installed — skipping Overture")
        return None, None
    w, s, e, n = bbox["west"], bbox["south"], bbox["east"], bbox["north"]
    bbox_tuple = (w, s, e, n)
    print("\n  [Overture Maps] Downloading vectors...")
    ov_buildings = ov_roads = None
    try:
        print("    → Buildings (Microsoft AI)...", end=" ", flush=True)
        reader = overturemaps.record_batch_reader("building", bbox_tuple)
        ov_buildings = gpd.GeoDataFrame.from_arrow(reader.read_all())
        print(f"✓ ({len(ov_buildings)})")
    except Exception as ex: print(f"✗ ({ex})")
    try:
        print("    → Roads/Segments (Meta AI)...", end=" ", flush=True)
        reader = overturemaps.record_batch_reader("segment", bbox_tuple)
        ov_roads = gpd.GeoDataFrame.from_arrow(reader.read_all())
        print(f"✓ ({len(ov_roads)})")
    except Exception as ex: print(f"✗ ({ex})")
    return ov_buildings, ov_roads


# ── Rasterization helper ──────────────────────────────────────────────────────
def geo_to_pixels(geometry, tx, ty, zoom, tile_size=256):
    result = []
    try:
        def _pts(coords):
            pts = []
            for c in coords:
                lon, lat = c[0], c[1]
                px, py = lat_lon_to_pixel(lat, lon, tx, ty, zoom, tile_size)
                pts.append([int(px), int(py)])
            return np.array(pts, dtype=np.int32) if pts else None

        gt = geometry.geom_type
        if gt == "Polygon":
            p = _pts(geometry.exterior.coords)
            if p is not None: result.append(p)
        elif gt == "MultiPolygon":
            for poly in geometry.geoms:
                p = _pts(poly.exterior.coords)
                if p is not None: result.append(p)
        elif gt == "LineString":
            p = _pts(geometry.coords)
            if p is not None: result.append(p)
        elif gt == "MultiLineString":
            for line in geometry.geoms:
                p = _pts(line.coords)
                if p is not None: result.append(p)
    except Exception:
        pass
    return result


def render_vector_tile(tx, ty, zoom, roads, buildings, landuse, tile_size=256):
    """Render vector data for one tile into a 256x256 BGR image."""
    img = np.full((tile_size, tile_size, 3), COLOR_BG, dtype=np.uint8)
    bounds = tile_bounds_lat_lon(tx, ty, zoom)
    n, s, e, w = bounds
    try:
        from shapely.geometry import box
        tile_box = box(w, s, e, n)
    except Exception:
        return img

    # Landuse (bottom)
    if landuse is not None and len(landuse) > 0:
        for _, row in landuse.iterrows():
            g = row.geometry
            if g is None or not g.intersects(tile_box): continue
            for pts in geo_to_pixels(g, tx, ty, zoom, tile_size):
                if len(pts) >= 3: cv2.fillPoly(img, [pts], COLOR_FARMLAND)

    # Roads (middle)
    if roads is not None and len(roads) > 0:
        for _, row in roads.iterrows():
            g = row.geometry
            if g is None or not g.intersects(tile_box): continue
            for pts in geo_to_pixels(g, tx, ty, zoom, tile_size):
                if len(pts) >= 2: cv2.polylines(img, [pts], False, COLOR_ROAD, 2)

    # Buildings (top)
    if buildings is not None and len(buildings) > 0:
        for _, row in buildings.iterrows():
            g = row.geometry
            if g is None or not g.intersects(tile_box): continue
            for pts in geo_to_pixels(g, tx, ty, zoom, tile_size):
                if len(pts) >= 3: cv2.fillPoly(img, [pts], COLOR_BUILDING)

    return img


# ── Phase 3: PKL Compiler ─────────────────────────────────────────────────────
def compile_satellite_pkl(mbtiles_path, pkl_path, zoom, source_name):
    """Compile a satellite MBTiles file into a PKL."""
    if not os.path.exists(mbtiles_path):
        print(f"  SKIP: {mbtiles_path} not found"); return
    conn = sqlite3.connect(mbtiles_path)
    rows = conn.execute(
        "SELECT zoom_level, tile_column, tile_row, tile_data FROM tiles WHERE zoom_level=?",
        (zoom,)).fetchall()
    conn.close()
    print(f"\n  [{source_name}] Compiling {len(rows)} tiles → {pkl_path}")

    tiles_dict = {}
    failed = 0
    for z, tx, ty_tms, blob in tqdm(rows, desc=f"  {source_name} PKL", unit="tile"):
        ty = (1 << z) - 1 - ty_tms
        arr = np.frombuffer(blob, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None: failed += 1; continue
        if img.shape[:2] != (256, 256): img = cv2.resize(img, (256, 256))
        tiles_dict[(z, tx, ty)] = {
            "image":  img,
            "bounds": tile_bounds_lat_lon(tx, ty, z),
        }

    _save_pkl(tiles_dict, pkl_path, zoom, source_name)
    print(f"  → {len(tiles_dict)} tiles saved ({failed} failed)")


def compile_vector_pkl(pkl_path, zoom, tile_keys, roads, buildings, landuse, source_name):
    """Render vector data into tile images and compile into a PKL."""
    print(f"\n  [{source_name}] Rendering {len(tile_keys)} vector tiles → {pkl_path}")
    tiles_dict = {}
    for z, tx, ty in tqdm(sorted(tile_keys), desc=f"  {source_name} PKL", unit="tile"):
        img = render_vector_tile(tx, ty, z, roads, buildings, landuse)
        tiles_dict[(z, tx, ty)] = {
            "image":  img,
            "bounds": tile_bounds_lat_lon(tx, ty, z),
        }
    _save_pkl(tiles_dict, pkl_path, zoom, source_name)
    print(f"  → {len(tiles_dict)} tiles saved")


def _save_pkl(tiles_dict, pkl_path, zoom, source_name):
    if not tiles_dict: return
    bbox = {
        "north": max(v["bounds"][0] for v in tiles_dict.values()),
        "south": min(v["bounds"][1] for v in tiles_dict.values()),
        "east":  max(v["bounds"][2] for v in tiles_dict.values()),
        "west":  min(v["bounds"][3] for v in tiles_dict.values()),
    }
    database = {
        "metadata": {
            "zoom_level": zoom, "tile_count": len(tiles_dict),
            "bbox": bbox, "source": source_name,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
        "tiles": tiles_dict,
    }
    os.makedirs(os.path.dirname(os.path.abspath(pkl_path)) or ".", exist_ok=True)
    with open(pkl_path, "wb") as f:
        pickle.dump(database, f, protocol=pickle.HIGHEST_PROTOCOL)
    size_mb = os.path.getsize(pkl_path) / (1024**2)
    print(f"  ✓ Saved: {pkl_path} ({size_mb:.1f} MB)")


def get_tile_keys_from_mbtiles(mbtiles_path, zoom):
    """Get set of (z, tx, ty_xyz) from an MBTiles file."""
    if not os.path.exists(mbtiles_path): return set()
    conn = sqlite3.connect(mbtiles_path)
    rows = conn.execute(
        "SELECT zoom_level, tile_column, tile_row FROM tiles WHERE zoom_level=?",
        (zoom,)).fetchall()
    conn.close()
    return {(z, tx, (1<<z)-1-ty_tms) for z, tx, ty_tms in rows}


# ── CLI ───────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(description="Build 4 independent PKL databases")
    p.add_argument("--lat",      type=float, default=LATITUDE)
    p.add_argument("--lon",      type=float, default=LONGITUDE)
    p.add_argument("--radius",   type=float, default=RADIUS_KM, help="Radius in km")
    p.add_argument("--min-zoom", type=int,   default=MIN_ZOOM)
    p.add_argument("--max-zoom", type=int,   default=MAX_ZOOM)
    p.add_argument("--out-dir",  default="databases", help="Output directory")
    p.add_argument("--skip-satellite", action="store_true")
    p.add_argument("--skip-vectors",   action="store_true")
    p.add_argument("--skip-pkl",       action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    bbox = bbox_from_center(args.lat, args.lon, args.radius)
    D = args.out_dir
    Z = args.max_zoom

    # Output paths
    google_mbt  = f"{D}/google_sat.mbtiles"
    esri_mbt    = f"{D}/esri_sat.mbtiles"
    google_pkl  = f"{D}/google_z{Z}.pkl"
    esri_pkl    = f"{D}/esri_z{Z}.pkl"
    osm_pkl     = f"{D}/osm_vectors_z{Z}.pkl"
    overture_pkl= f"{D}/overture_z{Z}.pkl"

    print("╔════════════════════════════════════════════════════════════╗")
    print("║    UAV GNSS-Denied Navigation — 4-Database Builder       ║")
    print("╠════════════════════════════════════════════════════════════╣")
    print(f"║  Center : ({args.lat:.6f}, {args.lon:.6f})              ║")
    print(f"║  Radius : {args.radius} km  |  Zoom: {args.min_zoom}–{Z}                    ║")
    print("╠════════════════════════════════════════════════════════════╣")
    print("║  DB 1: Google Satellite    →  google_z18.pkl             ║")
    print("║  DB 2: ESRI World Imagery  →  esri_z18.pkl               ║")
    print("║  DB 3: OSM Vectors         →  osm_vectors_z18.pkl        ║")
    print("║  DB 4: Overture Maps       →  overture_z18.pkl           ║")
    print("╚════════════════════════════════════════════════════════════╝")

    t0 = time.time()

    # ── Phase 1: Satellite tiles ──────────────────────────────────────────────
    if not args.skip_satellite:
        print("\n" + "─"*60)
        print("  PHASE 1: Satellite Imagery")
        print("─"*60)
        conn = init_mbtiles(google_mbt)
        download_satellite(conn, bbox, "google", args.min_zoom, Z)
        conn.close()

        conn = init_mbtiles(esri_mbt)
        download_satellite(conn, bbox, "esri", args.min_zoom, Z)
        conn.close()

    # ── Phase 2: Vector data ──────────────────────────────────────────────────
    roads = buildings = landuse = ov_buildings = ov_roads = None
    if not args.skip_vectors:
        print("\n" + "─"*60)
        print("  PHASE 2: Vector Data")
        print("─"*60)
        roads, buildings, landuse = download_osm(bbox)
        ov_buildings, ov_roads = download_overture(bbox)

    # ── Phase 3: Compile all 4 PKLs ──────────────────────────────────────────
    if not args.skip_pkl:
        print("\n" + "─"*60)
        print("  PHASE 3: Compiling 4 PKL Databases")
        print("─"*60)

        # DB 1: Google satellite
        compile_satellite_pkl(google_mbt, google_pkl, Z, "Google Satellite")

        # DB 2: ESRI satellite
        compile_satellite_pkl(esri_mbt, esri_pkl, Z, "ESRI World Imagery")

        # Get tile grid from satellite downloads for vector rendering
        tile_keys = get_tile_keys_from_mbtiles(google_mbt, Z)
        if not tile_keys:
            tile_keys = get_tile_keys_from_mbtiles(esri_mbt, Z)

        if tile_keys:
            # DB 3: OSM vectors
            if roads is not None or buildings is not None or landuse is not None:
                compile_vector_pkl(osm_pkl, Z, tile_keys, roads, buildings, landuse, "OSM Vectors")
            else:
                print("  [OSM] No vector data available — skipping osm_vectors.pkl")

            # DB 4: Overture vectors
            if ov_buildings is not None or ov_roads is not None:
                compile_vector_pkl(overture_pkl, Z, tile_keys, ov_roads, ov_buildings, None, "Overture Maps")
            else:
                print("  [Overture] No vector data available — skipping overture.pkl")
        else:
            print("  WARNING: No tile keys found — vector PKLs cannot be compiled")

    elapsed = time.time() - t0
    print(f"\n{'='*60}")
    print(f"  BUILD COMPLETE in {elapsed:.0f}s")
    print(f"  Output directory: {D}/")
    print(f"    DB 1 → {google_pkl}")
    print(f"    DB 2 → {esri_pkl}")
    print(f"    DB 3 → {osm_pkl}")
    print(f"    DB 4 → {overture_pkl}")
    print(f"\n  Run the navigator with all 4 databases:")
    print(f"    python3 main.py \\")
    print(f"      --pkl {google_pkl} \\")
    print(f"      --pkl {esri_pkl} \\")
    print(f"      --pkl {osm_pkl} \\")
    print(f"      --pkl {overture_pkl}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
