# UAV GNSS-Denied Visual Navigation System
## Complete Technical Documentation

> **Project**: MOONFLYER Competition 2026 — GNSS-Denied Navigation  
> **Hardware Target**: Radxa Cubie A7Z SBC (8GB RAM)  
> **Flight Area**: Yunlin County, Taiwan (~23.73°N, 120.37°E)  
> **Last Updated**: June 9, 2026

---

## 1. System Overview

This system replaces jammed/denied GNSS signals on a competition UAV using **only a downward-facing camera and an offline satellite map database**. It produces standard NMEA sentences ($GPGGA/$GPRMC) over UART to the Pixhawk flight controller, making it a transparent GPS replacement.

### Architecture: Dual-Pipeline Fusion

```mermaid
graph TD
    CAM[📹 Camera Frame] --> HF[⚡ High-Freq Pipeline<br/>~30 Hz]
    CAM --> LF[🎯 Low-Freq Pipeline<br/>~2-5 Hz]
    HF --> FUSE[🔀 Position Fusion]
    LF --> FUSE
    FUSE --> NMEA[📡 NMEA → Pixhawk]
    FUSE --> UDP[📶 UDP Telemetry]
    FUSE --> HUD[🖥️ HUD Display]
```

| Pipeline | Purpose | Method | Frequency |
|----------|---------|--------|-----------|
| **High-Frequency** | Smooth dead-reckoning between map locks | LK Optical Flow + CameraTransform 3D raycasting | Every frame (~30 Hz) |
| **Low-Frequency** | Absolute position fix from satellite map | SuperPoint + LightGlue feature matching | Every frame processed (~2-5 Hz) |

---

## 2. Integrated Methods

### 2.1 CameraTransform 3D Raycasting

**File**: [camera_model.py](file:///home/rizky/SYNCTHING/Python/gnss-competition-2026/rizky-program/UAV-GNSS/vision_pipeline/camera_model.py)

**What it does**: Uses the `cameratransform` Python library to build a full 3D camera model that performs accurate pixel → ground-plane GPS coordinate projection, accounting for camera tilt, heading, altitude, and lens geometry.

**Key functions**:
- `pixel_to_gps(u, v)` → `(lat, lon)` via ground-plane raycasting
- `gps_to_pixel(lat, lon)` → `(u, v)` for HUD overlay
- `compute_optical_flow_displacement(dx_px, dy_px)` → `(d_lat, d_lon)`
- `get_ground_footprint()` → camera coverage polygon
- `update_pose(lat, lon, alt_m, heading_deg)` — dynamic extrinsic updates

**Where it's used**:
1. **Visual Odometry** ([visual_odometry.py](file:///home/rizky/SYNCTHING/Python/gnss-competition-2026/rizky-program/UAV-GNSS/vision_pipeline/visual_odometry.py)) — converts optical flow pixel displacement to GPS displacement using 3D raycasting instead of flat-earth GSD approximation
2. Falls back to flat-earth GSD if `cameratransform` is not installed

### 2.2 SuperPoint + LightGlue Feature Matching

**File**: [superpoint_matcher.py](file:///home/rizky/SYNCTHING/Python/gnss-competition-2026/rizky-program/UAV-GNSS/vision_pipeline/superpoint_matcher.py)

**What it does**: Uses deep-learned keypoint detection (SuperPoint) and learned matching (LightGlue) to match the live camera frame against satellite map tile composites. This works across seasonal appearance changes where traditional matchers (ORB/AKAZE) fail.

**Key features**:
- GPU-accelerated (CUDA) with CPU fallback
- 4-way rotation search (0°/90°/180°/270°) for heading discovery when compass is unavailable
- CLAHE contrast equalization before feature extraction
- Altitude-aware query rescaling to match tile GSD
- Tile composite feature caching (LRU, 256 entries)
- Geometric homography validation: convexity, scale, aspect ratio checks
- 12-inlier minimum gate on RANSAC

### 2.3 Lucas-Kanade Optical Flow (Dead Reckoning)

**File**: [visual_odometry.py](file:///home/rizky/SYNCTHING/Python/gnss-competition-2026/rizky-program/UAV-GNSS/vision_pipeline/visual_odometry.py)

**What it does**: Tracks frame-to-frame pixel displacement using KLT optical flow to provide continuous dead-reckoned position updates between absolute map locks.

**Key features**:
- `goodFeaturesToTrack` + `calcOpticalFlowPyrLK`
- 50m/frame jump detection gate (prevents tracking glitches)
- CameraTransform integration for 3D-aware displacement conversion
- Heading-rotated displacement vectors
- Auto re-detection when trackable points drop below threshold

### 2.4 Monocular Depth Scale Recovery

**File**: [depth_estimator.py](file:///home/rizky/SYNCTHING/Python/gnss-competition-2026/rizky-program/UAV-GNSS/vision_pipeline/depth_estimator.py)

**What it does**: Uses Depth Anything V2 (small/quantized) to estimate a metric scale factor (metres per pixel) from monocular depth, improving the accuracy of optical flow displacement conversion.

- Runs every 5 frames to reduce SBC computational load
- FP16 mode available for GPU acceleration

### 2.5 Multi-Database Expanding Radius Search

**File**: [multi_db_search.py](file:///home/rizky/SYNCTHING/Python/gnss-competition-2026/rizky-program/UAV-GNSS/vision_pipeline/multi_db_search.py)

**What it does**: Orchestrates the absolute position search across multiple satellite databases (ESRI, Google, etc.) with expanding search radius and multiple safety gates.

**Safety gates**:
- **Bounding Box Gate**: Rejects matches outside the flight area
- **Motion Constraint Gate**: Rejects matches >50m (tracking) or >1000m (recovery) from last valid position
- **Temporal Consistency Gate**: Rejects outliers vs. recent position history median
- **Ambiguity Gate**: Rejects when 2nd-best match is ≥85% of top match confidence

### 2.6 Composite Tile Matching (ORB/NCC/Edge Fallback)

**File**: [composite_matcher.py](file:///home/rizky/SYNCTHING/Python/gnss-competition-2026/rizky-program/UAV-GNSS/vision_pipeline/composite_matcher.py)

**Three strategies tried in order**:
1. **NCC Template Matching** — season-invariant, CLAHE-equalized, multi-scale (0.7x–1.3x)
2. **ORB Feature Matching** — structural feature matching with RANSAC
3. **Canny Edge Template Matching** — pure structural edge correlation

---

## 3. Video Streaming: Frame-by-Frame vs. Livestream

> [!IMPORTANT]
> The `--sequential` flag controls this behavior.

| Flag | Mode | Behavior |
|------|------|----------|
| `--sequential` | **Frame-by-frame** | Processes EVERY frame in order. No dropping. Slower but deterministic. Best for offline testing. |
| *(no flag)* | **Livestream (async)** | Producer-consumer with `Queue(maxsize=1)`. **Drops stale frames** so the algorithm only processes the most recent frame. Simulates real SBC pressure. |

The `AsyncVideoStreamer` class in [video_streamer.py](file:///home/rizky/SYNCTHING/Python/gnss-competition-2026/rizky-program/UAV-GNSS/tests/video_streamer.py) implements both modes:
- **Realtime mode** (default): Capture thread runs at full speed, drops old frames
- **Sequential mode** (`--sequential`): Capture thread waits for consumer, zero drops

---

## 4. Module Inventory

### Production Pipeline (`vision_pipeline/`)

| Module | Lines | Purpose |
|--------|-------|---------|
| [camera_model.py](file:///home/rizky/SYNCTHING/Python/gnss-competition-2026/rizky-program/UAV-GNSS/vision_pipeline/camera_model.py) | 261 | CameraTransform 3D raycasting model |
| [visual_odometry.py](file:///home/rizky/SYNCTHING/Python/gnss-competition-2026/rizky-program/UAV-GNSS/vision_pipeline/visual_odometry.py) | 209 | LK optical flow dead-reckoning |
| [superpoint_matcher.py](file:///home/rizky/SYNCTHING/Python/gnss-competition-2026/rizky-program/UAV-GNSS/vision_pipeline/superpoint_matcher.py) | 527 | SuperPoint+LightGlue matching with rotation |
| [multi_db_search.py](file:///home/rizky/SYNCTHING/Python/gnss-competition-2026/rizky-program/UAV-GNSS/vision_pipeline/multi_db_search.py) | 476 | Multi-database expanding radius orchestrator |
| [composite_matcher.py](file:///home/rizky/SYNCTHING/Python/gnss-competition-2026/rizky-program/UAV-GNSS/vision_pipeline/composite_matcher.py) | 539 | ORB + NCC + Edge fallback matcher |
| [spiral_search.py](file:///home/rizky/SYNCTHING/Python/gnss-competition-2026/rizky-program/UAV-GNSS/vision_pipeline/spiral_search.py) | ~300 | Concentric tile spiral for recovery |
| [confidence_gate.py](file:///home/rizky/SYNCTHING/Python/gnss-competition-2026/rizky-program/UAV-GNSS/vision_pipeline/confidence_gate.py) | ~125 | Confidence scoring and rejection |
| [homography.py](file:///home/rizky/SYNCTHING/Python/gnss-competition-2026/rizky-program/UAV-GNSS/vision_pipeline/homography.py) | ~300 | Coordinate extraction from homography |
| [preprocessor.py](file:///home/rizky/SYNCTHING/Python/gnss-competition-2026/rizky-program/UAV-GNSS/vision_pipeline/preprocessor.py) | ~200 | CLAHE + conservative HSV masking |
| [feature_matcher.py](file:///home/rizky/SYNCTHING/Python/gnss-competition-2026/rizky-program/UAV-GNSS/vision_pipeline/feature_matcher.py) | ~350 | AKAZE+ORB ensemble fallback |
| [depth_estimator.py](file:///home/rizky/SYNCTHING/Python/gnss-competition-2026/rizky-program/UAV-GNSS/vision_pipeline/depth_estimator.py) | ~80 | Depth Anything V2 scale recovery |
| [image_capture.py](file:///home/rizky/SYNCTHING/Python/gnss-competition-2026/rizky-program/UAV-GNSS/vision_pipeline/image_capture.py) | ~200 | MIPI CSI / USB camera capture thread |
| [dynamic_search.py](file:///home/rizky/SYNCTHING/Python/gnss-competition-2026/rizky-program/UAV-GNSS/vision_pipeline/dynamic_search.py) | ~300 | Dynamic radius search with bbox |
| [pipeline.py](file:///home/rizky/SYNCTHING/Python/gnss-competition-2026/rizky-program/UAV-GNSS/vision_pipeline/pipeline.py) | ~500 | Core pipeline classes |
| [srt_parser.py](file:///home/rizky/SYNCTHING/Python/gnss-competition-2026/rizky-program/UAV-GNSS/vision_pipeline/srt_parser.py) | ~300 | SRT Telemetry parser |
| [tile_loader.py](file:///home/rizky/SYNCTHING/Python/gnss-competition-2026/rizky-program/UAV-GNSS/vision_pipeline/tile_loader.py) | ~150 | Handles asynchronous tile loading |

### Entry Points

| File | Purpose |
|------|---------|
| [main.py](file:///home/rizky/SYNCTHING/Python/gnss-competition-2026/rizky-program/UAV-GNSS/main.py) | **Unified Orchestrator**: Supports offline video simulation (with HUD/CSV logging) and production camera/NMEA output |

### Infrastructure

| Module | Purpose |
|--------|---------|
| [config.py](file:///home/rizky/SYNCTHING/Python/gnss-competition-2026/rizky-program/UAV-GNSS/config.py) | System-wide configuration (camera, thresholds, bbox) |
| [map_database/mbtiles_store.py](file:///home/rizky/SYNCTHING/Python/gnss-competition-2026/rizky-program/UAV-GNSS/map_database/mbtiles_store.py) | MBTiles store (optimized SQLite) |
| [map_database/tile_math.py](file:///home/rizky/SYNCTHING/Python/gnss-competition-2026/rizky-program/UAV-GNSS/map_database/tile_math.py) | Web Mercator ↔ lat/lon math |
| [nmea_output/nmea_builder.py](file:///home/rizky/SYNCTHING/Python/gnss-competition-2026/rizky-program/UAV-GNSS/nmea_output/nmea_builder.py) | $GPGGA + $GPRMC sentence builder |
| [nmea_output/serial_injector.py](file:///home/rizky/SYNCTHING/Python/gnss-competition-2026/rizky-program/UAV-GNSS/nmea_output/serial_injector.py) | UART output to Pixhawk |
| [utils/health_monitor.py](file:///home/rizky/SYNCTHING/Python/gnss-competition-2026/rizky-program/UAV-GNSS/utils/health_monitor.py) | System health reporting |
| [utils/logger.py](file:///home/rizky/SYNCTHING/Python/gnss-competition-2026/rizky-program/UAV-GNSS/utils/logger.py) | Logging setup |

### Tools

| Tool | Purpose |
|------|---------|
| [tools/mbtiles_to_pkl.py](file:///home/rizky/SYNCTHING/Python/gnss-competition-2026/rizky-program/UAV-GNSS/tools/mbtiles_to_pkl.py) | Convert .mbtiles → .pkl RAM database |
| [tools/build_database.py](file:///home/rizky/SYNCTHING/Python/gnss-competition-2026/rizky-program/UAV-GNSS/tools/build_database.py) | Build databases from tile sources |
| [tools/verify_pkl.py](file:///home/rizky/SYNCTHING/Python/gnss-competition-2026/rizky-program/UAV-GNSS/tools/verify_pkl.py) | Verify PKL database coverage |
| [database_builder/tile_scraper.py](file:///home/rizky/SYNCTHING/Python/gnss-competition-2026/rizky-program/UAV-GNSS/database_builder/tile_scraper.py) | Download satellite tiles |

---

## 5. Testing & Simulation Procedures

### 5.1 Prerequisites

```bash
cd /home/rizky/SYNCTHING/Python/gnss-competition-2026/rizky-program/UAV-GNSS
pip install -r requirements.txt
# Ensure databases/chiayi.mbtiles exists
python3 -c "import torch; print(torch.cuda.is_available())"  # Check GPU
```

### 5.2 Offline Video Simulation Run

Run the unified orchestrator with a video source and its corresponding SRT telemetry:

```bash
python3 main.py \
    --source CHIAYI/20260610_153516_cam0.mkv \
    --srt CHIAYI/20260610_153516_cam0.srt \
    --db databases/chiayi.mbtiles \
    --limit 500 \
    --export-html
```

This processes the video and produces a flight accuracy log at the end, comparing the visual navigation output with the SRT ground truth coordinates.

### 5.3 Live Camera (SBC Deployment)

To deploy with live camera feed:

```bash
python3 main.py --seed-lat 23.7243231 --seed-lon 120.3744470
```

Or with simulation flags for hardware bench testing:

```bash
python3 main.py --sim-camera --sim-nmea --debug
```

### 5.6 Unit Tests

```bash
python3 -m pytest tests/test_tile_math.py -v
python3 -m pytest tests/test_homography.py -v
```

### 5.7 Database Verification

```bash
python3 tools/verify_pkl.py             # Check PKL coverage
python3 tests/check_db.py               # Quick DB sanity check
python3 tools/verify_spiral_search.py    # Verify search patterns
```

### 5.8 Key CLI Flags Reference

| Flag | Default | Description |
|------|---------|-------------|
| `--source` | **Required** | Camera index (0) or video file path |
| `--srt` | None | Path to .srt telemetry file (required for video) |
| `--db` | **Required** | Path to .mbtiles database file |
| `--out` | `logs/` | Output CSV log path |
| `--display` | Off | Show live cv2 overlay window |
| `--serial` | None | Serial port for NMEA output (e.g. /dev/ttyUSB0) |
| `--seed-lat`/`lon` | None | Initial seed coordinates |
| `--debug` | Off | Enable DEBUG logging |
| `--limit` | None | Limit number of frames to process in video mode |
| `--export-html` | Off | Generate interactive HTML map from CSV results at end of run |

---

## 6. What to Look For During Testing

| HUD Status | Color | Meaning |
|------------|-------|---------|
| **MAP LOCK** | 🟢 Green | High-confidence absolute position from satellite matching |
| **VO FALLBACK** | 🟠 Orange | Dead-reckoning via optical flow (expected during turns) |
| **SEARCHING** | 🔴 Red | No position estimate available |

**Key log messages**:
- `[SP-MATCH] matched=X inliers=Y` — SuperPoint matching result
- `TILE BOUNDARY CROSSED` — Drone moved to a new map tile
- `RECOVERY INDIVIDUAL TILE SEARCH` — Entered recovery mode after 3+ failures
- `BBOX REJECTED` — Match rejected (outside flight area)
- `MOTION CONSTRAINT REJECTED` — Match rejected (too far from last position)

---

---
## Navigation State Machine

The pipeline operates in five discrete states. All modules read `nav_state` to govern their behaviour.

| State | Code | Description |
|---|---|---|
| BOOT | `NAV: BOOT` | Hardware initialisation. Mounts .mbtiles SQLite database, initialises camera stream, checks CUDA availability for SuperPoint/LightGlue on Jetson Orin Nano GPU. |
| DEAD RECKONING | `NAV: DR` | High-frequency LK Optical Flow tracking. Integrates signed (dx, dy) pixel displacement into WGS84 position at ~30Hz. Active when no absolute map lock is available. Looming compensation active during altitude change. |
| MAP LOCK | `NAV: MAP_LOCK` | Absolute position confirmed. SuperPoint/LightGlue match passed geometric gate (adaptive threshold + inlier floor). Kalman Filter drift reset. VO re-anchored to confirmed WGS84 coordinates. |
| SEARCH | `NAV: SEARCH` | Map lock lost. Background process expands spiral search radius across .mbtiles database. Adaptive gate threshold grows with time since last lock. |
| RECOVERY | `NAV: RECOVERY` | Complete tracking failure. spiral_search.py scans concentric tile rings from last known position. Motion Constraint Gate fully open. Inlier floor (≥12) remains active. |

### State Transition Rules
* BOOT → DR: Camera stream active, first frame received
* DR → MAP_LOCK: Match confidence > threshold AND inliers ≥ 12 AND within adaptive gate threshold
* MAP_LOCK → DR: Confidence drops below threshold for N frames
* DR → SEARCH: lost_frames > 30
* SEARCH → MAP_LOCK: Recovery match confirmed
* SEARCH → RECOVERY: lost_frames > 300 (~10 seconds at 30Hz)
* RECOVERY → MAP_LOCK: spiral_search finds confirmed tile
---

## 7. File Structure (After Cleanup)

```
UAV-GNSS/
├── main.py                          ← SBC production entry point
├── config.py                        ← System configuration
├── pipeline_diagram.drawio          ← Pipeline architecture diagram
├── requirements.txt                 ← Python dependencies
├── setup.sh                         ← Environment setup script
├── maguang.waypoints                ← Flight waypoints
├── ardupilot_params.param           ← ArduPilot parameters
├── flight_area_db.pkl               ← Primary map database (~1GB)
├── send-dummy-gps.py                ← GPS injection test tool
│
├── vision_pipeline/                 ← Core vision algorithms
│   ├── camera_model.py              ← CameraTransform 3D raycasting
│   ├── visual_odometry.py           ← LK optical flow dead-reckoning
│   ├── superpoint_matcher.py        ← SuperPoint+LightGlue matcher
│   ├── multi_db_search.py           ← Multi-DB search orchestrator
│   ├── composite_matcher.py         ← ORB/NCC/Edge fallback matcher
│   ├── spiral_search.py             ← Concentric tile recovery search
│   ├── confidence_gate.py           ← Confidence scoring
│   ├── homography.py                ← Coordinate extraction
│   ├── preprocessor.py              ← CLAHE + HSV masking
│   ├── feature_matcher.py           ← AKAZE+ORB ensemble
│   ├── depth_estimator.py           ← Depth Anything V2
│   ├── image_capture.py             ← Camera capture thread
│   ├── dynamic_search.py            ← Dynamic radius search
│   ├── pipeline.py                  ← Core pipeline classes
│   ├── srt_parser.py                ← SRT Telemetry parser
│   └── tile_loader.py               ← Async tile loader
│
├── map_database/                    ← Tile storage layer
│   ├── mbtiles_store.py             ← MBTiles SQLite reader
│   └── tile_math.py                 ← Web Mercator ↔ GPS math
│
├── nmea_output/                     ← GPS output to Pixhawk
│   ├── nmea_builder.py              ← $GPGGA/$GPRMC builder
│   ├── serial_injector.py           ← UART serial writer
│   └── checksum.py                  ← NMEA checksum
│
├── utils/                           ← Shared utilities
│   ├── health_monitor.py            ← System health reporting
│   ├── logger.py                    ← Logging setup
│   └── geo_math.py                  ← Haversine, bearing
│
├── tests/                           ← Testing & benchmarking
│   ├── video_streamer.py            ← Async video streaming
│   ├── test_tile_math.py            ← Tile math unit tests
│   ├── test_homography.py           ← Homography unit tests
│   └── check_db.py                  ← Database sanity check
│
├── tools/                           ← Database building tools
│   ├── mbtiles_to_pkl.py            ← MBTiles → PKL converter
│   ├── build_database.py            ← Database builder
│   ├── verify_pkl.py                ← PKL coverage verifier
│   └── verify_spiral_search.py      ← Search pattern verifier
│
├── database_builder/                ← Tile scraping
│   └── tile_scraper.py              ← Satellite tile downloader
│
├── databases/                       ← Map database files
│   ├── esri_sat.mbtiles             ← ESRI satellite tiles
│   ├── google_sat.mbtiles           ← Google satellite tiles
│   ├── esri_z18.pkl                 ← ESRI PKL database
│   ├── google_z18.pkl               ← Google PKL database
│   └── ...
│
└── vgps/                            ← GEMINI.md reference impl.
    ├── main.py                      ← MBTiles-based orchestrator
    ├── database/                    ← MBTiles reader + tile math
    ├── matching/                    ← SuperGlue + fallback matchers
    ├── tracking/                    ← LK tracker + depth
    ├── telemetry/                   ← NMEA + binary packets
    ├── visualization/               ← OpenCV HUD
    ├── utils/                       ← Geo math + logger
    └── tools/                       ← Diagnostics (inspect, verify, export)
```

---

## 8. June 2026 Optimization & Stability Upgrades

Over June 15–16, 2026, the visual navigation pipeline was upgraded to address tracking drift, Kalman Filter latency, and system crashes on the flight footage.

### 8.1 Critical Bug Fixes
- **Heading Sign Correction:** Resolved a sign flip in rotation-based heading discovery and homography yaw decomposition:
  - Inside `superpoint_matcher.py`: corrected to `best_heading = (heading_deg - float(rot_deg)) % 360.0`
  - Inside `homography.py`: corrected to `heading_deg = (heading_est - rot_deg + yaw_deg) % 360.0`
- **Homography Plane Normal Constraint:** Changed `constraint_b = n[2] < 0` to `n[2] > 0` in `homography.py` to correctly accept physical downward-facing camera normal vectors relative to the camera frame.
- **Matcher Lost-Frames Bypass:** Fixed a logic bug in `multi_db_search.py` where matches with confidence below threshold were bypassing the match failure logic. Removed incorrect recovery seed tile resets to prevent coordinate jumps.

### 8.2 Relative Dead Reckoning & Latency Upgrades
- **Low Altitude Matcher Gate:** Added a relative altitude check (`alt_m >= 30.0`) in both `main.py` and the background search thread (`pipeline.py`). Map matching is completely gated off when the UAV is below 30 meters AGL to prevent aliased false-positives during climbing.
- **Direct Kalman Filter Position Synchronization:** Modified the absolute correction handler in `main.py` to directly synchronize the Kalman state position components (`kf.x[0]`, `kf.x[1]`) with the latency-compensated position (`dr_sm_lat`, `dr_sm_lon`) instead of running the standard update on delayed coordinates, eliminating spatial lag.
- **Telemetry Altitude Prioritization:** Gated the absolute altitude override in `main.py` with `if telem is None`. This ensures that high-fidelity telemetry altitude is preserved and never overwritten by noisy homography-based altitude estimates, preventing `AssertionError` crashes below 5.0m AGL.
- **Epoch Standardization:** Updated `ReAnchoredOdometry` history buffer and reset methods in `pipeline.py` to use standardized timestamps for correct latency compensation.

### 8.3 Benchmarking & Verification
Following these upgrades, the offline flight simulation on the Chiayi dataset completed successfully with **0 crashes** (Exit code: 0) and the following accuracy improvements:
- **Mean Tracking Error:** Reduced from **241.27 m** to **55.18 m**.
- **Max Tracking Error:** Reduced from **521.79 m** to **154.41 m**.
- **Final Tracking Error:** Reduced from **521.52 m** to **152.56 m**.
- **Accuracy Within 100m:** Increased from **7.2%** to **87.8%**.

