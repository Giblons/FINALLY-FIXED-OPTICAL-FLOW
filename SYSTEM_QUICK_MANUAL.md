# UAV GNSS-Denied Navigation — Quick Manual

> **MOONFLYER 2026** · Camera + offline satellite map → synthetic GPS for Pixhawk  
> **Last updated:** June 20, 2026  
> **Full reference:** [full_system_documentation.md](full_system_documentation.md) · **Diagram:** [pipeline_diagram.drawio](pipeline_diagram.drawio)

---

## What it does (30 seconds)

The drone loses GNSS. A downward camera still sees the ground. This system:

1. **Matches** each frame to pre-downloaded satellite tiles (SuperPoint + LightGlue).
2. **Tracks** motion between matches with optical flow (Lucas–Kanade).
3. **Fuses** both into a smooth WGS84 position.
4. **Outputs** `$GPGGA` / `$GPRMC` over UART so ArduPilot thinks it has GPS.

```mermaid
flowchart LR
    CAM[Camera / Video] --> MAIN[Main loop ~30 Hz]
  CAM --> BG[Background matcher]
    DB[(.mbtiles map)] --> BG
    BG -->|lat, lon, conf| MAIN
    MAIN --> NMEA[NMEA → Pixhawk]
    MAIN --> UDP[UDP JSON telemetry]
    MAIN --> CSV[Flight CSV log]
```

---

## Navigation states

Only **three** runtime states in `main.py`:

| State | HUD label | Meaning |
|-------|-----------|---------|
| **BOOT** | `NAV: BOOT` | Starting up, waiting for first frame / armed |
| **MAP_LOCK** | `NAV: MAP_LOCK` | Recent high-confidence map fix (green) |
| **DR** | `NAV: DR` | Dead reckoning — optical flow between map locks (cyan) |

Map matching is **disabled below `--match-alt-min`** (default **20 m AGL**) during climb.

```mermaid
stateDiagram-v2
    [*] --> BOOT
    BOOT --> DR: first frame / armed
    DR --> MAP_LOCK: conf ≥ 0.35, inliers ≥ 12
    MAP_LOCK --> DR: lost_frames > 90 (~3 s)
```

Recovery search (spiral tiles, relaxed gates) runs **inside the background matcher** — not as separate nav states.

---

## Methods at a glance

| Layer | Method | Module | Role |
|-------|--------|--------|------|
| Absolute fix | SuperPoint + LightGlue | `superpoint_matcher.py` | Deep feature match vs satellite tiles |
| Fallback match | ORB + FLANN | `orb_flann_matcher.py` | Faster classical matcher |
| Dead reckoning | LK optical flow | `visual_odometry.py` | Frame-to-frame motion ~30 Hz |
| Geometry | CameraTransform raycast | `camera_model.py` | Pixel → ground GPS |
| Scale hint | Depth Anything V2 | `depth_estimator.py` | Metres-per-pixel (every 5 frames) |
| Search | Multi-DB + spiral | `multi_db_search.py`, `spiral_search.py` | Tile lookup + recovery |
| Validation | Homography RANSAC | `homography.py` | ≥12 inliers, geometric gates |
| Smoothing | Kalman filter | `utils/kalman_filter.py` | Position fusion |
| Map store | MBTiles SQLite | `map_database/mbtiles_store.py` | Offline tile database |

---

## Setup (once)

```bash
cd UAV-GNSS
python3 -m venv .venv-gnss && source .venv-gnss/bin/activate
pip install -r requirements.txt

# Optional SBC setup (UART, system packages)
sudo bash setup.sh
```

Edit **`config.py`** → `flight_test_bbox` for your competition area.

---

## How to run — `main.py`

**Required:** `--source` and `--db`

### Offline video test (recommended first)

```bash
python main.py \
  --source CHIAYI/20260610_153516_cam0.mkv \
  --srt CHIAYI/20260610_153516_cam0.srt \
  --db databases/chiayi.mbtiles \
  --display \
  --limit 500 \
  --export-html
```

- Video mode uses **`SequentialVideoReader`** — every frame, no drops.
- `--srt` supplies Pixhawk telemetry (seed GPS, heading, altitude).
- `--export-html` builds an interactive map in `logs/`.

### Live camera (competition)

```bash
python main.py \
  --source 0 \
  --db databases/maguang.mbtiles \
  --serial /dev/ttyUSB0 \
  --seed-lat 23.7243231 \
  --seed-lon 120.3744470
```

- Camera mode uses **`AsyncVideoStreamer(realtime=True)`** — drops stale frames.
- `--serial` sends NMEA to Pixhawk at 115200 baud.

### All `main.py` flags

| Flag | Default | Description |
|------|---------|-------------|
| `--source` | *(required)* | Camera index (`0`) or video path (`.mkv`, `.mp4`) |
| `--db` | *(required)* | Path to `.mbtiles` database |
| `--srt` | — | Pixhawk `.srt` sidecar (video mode) |
| `--out` | `logs/flight_<ts>.csv` | CSV log path |
| `--display` | off | OpenCV HUD window |
| `--serial` | — | UART port for NMEA (e.g. `/dev/ttyUSB0`) |
| `--seed-lat` / `--seed-lon` | SRT or bbox centre | Takeoff position before jamming |
| `--debug` | off | DEBUG logging |
| `--limit` | all frames | Max frames (video only) |
| `--export-html` | off | Post-flight Folium map from CSV |
| `--match-alt-min` | `20.0` | Min AGL (m) to enable map matching |
| `--srt-offset-ms` | `0` | Shift SRT sync (+ = SRT ahead of video) |
| `--waypoints` | — | Mission Planner `.txt` for map overlay |
| `--udp-ip` | `127.0.0.1` | UDP telemetry destination |
| `--udp-port` | `13131` | UDP telemetry port |
| `--no-udp` | off | Disable UDP JSON broadcast |

---

## Database tools

### Download tiles

```bash
# Chiayi flight area from SRT bounds
python database_builder/download_chiayi.py \
  --out databases/chiayi.mbtiles --source google --threads 8

# Maguang competition area (2 km radius, all sources)
python database_builder/download_maguang.py --out databases/maguang.mbtiles
```

### Generic scraper

```bash
python -m database_builder.tile_scraper \
  --bbox 23.72 120.37 23.73 120.38 \
  --zoom 18 --source esri --output databases/esri/
```

| `tile_scraper` flag | Description |
|---------------------|-------------|
| `--bbox S W N E` | South, West, North, East (degrees) |
| `--zoom` | Tile zoom (default 18) |
| `--source` | `esri`, `google`, `bing`, … |
| `--output` | Download directory or PKL path |
| `--workers` | Parallel threads (default 4) |
| `--compile TILE_DIR` | Build PKL from downloaded tiles |
| `--all-sources` | Download all providers |

### Convert & verify

```bash
python tools/mbtiles_to_pkl.py -i databases/chiayi.mbtiles -o flight_area_db.pkl -z 18
python tools/verify_pkl.py flight_area_db.pkl --check-coverage
python tools/trim_mbtiles_z18.py          # strip non-Z18 zoom levels
python tools/verify_spiral_search.py      # unit tests for spiral math
```

| `mbtiles_to_pkl` flag | Description |
|-----------------------|-------------|
| `-i` / `--input` | Source `.mbtiles` |
| `-o` / `--output` | Output `.pkl` |
| `-z` / `--zoom` | Zoom level (default 18) |
| `-b` / `--bbox` | Optional crop: `north=…,south=…,east=…,west=…` |
| `--precompute-kp` | Pre-compute AKAZE keypoints |
| `--workers` | Parallel decode threads |

### Post-flight map (standalone)

```bash
python tools/live_map.py --csv logs/flight_20260620_165740.csv --output logs/map.html
```

---

## HUD colours

| Colour | Status | Meaning |
|--------|--------|---------|
| Green | `MAP_LOCK` | Strong satellite match |
| Cyan | `DR` | Optical-flow dead reckoning |
| Blue | `BOOT` | Initialising |

---

## Useful log lines

| Message | Meaning |
|---------|---------|
| `[SP-MATCH] matched=X inliers=Y` | SuperPoint result |
| `Map matching enabled for frames with rel_alt >= 20.0 m` | Altitude gate active |
| `BBOX REJECTED` | Match outside flight area |
| `MOTION CONSTRAINT REJECTED` | Match too far from last position |
| `RECOVERY INDIVIDUAL TILE SEARCH` | Spiral recovery in background |

---

## File map

```
main.py                 ← run this
config.py               ← bbox, thresholds, camera
pipeline_diagram.drawio ← visual architecture (open in draw.io)
vision_pipeline/        ← all vision algorithms
map_database/         ← MBTiles reader + tile math
nmea_output/            ← NMEA builder + serial
tools/                  ← database + map utilities
database_builder/       ← tile download scripts
tests/                  ← video streamer + unit tests
```
