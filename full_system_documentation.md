# UAV GNSS-Denied Visual Navigation System

## Technical Documentation & Status Report

> **Project**: MOONFLYER Competition 2026 — GNSS-Denied Navigation  
> **Hardware Target**: NVIDIA Jetson Orin Nano (Secondary/Alternative: Radxa Cubie A7Z SBC)  
> **Camera Setup**: 640x480 Resolution, 73° FOV  
> **Flight Area**: Chiayi / Yunlin County, Taiwan (~23.73°N, 120.37°E)  
> **Last Updated**: June 22, 2026  
> **Quick Start**: [SYSTEM_QUICK_MANUAL.md](SYSTEM_QUICK_MANUAL.md) · **Diagram**: [pipeline_diagram.drawio](pipeline_diagram.drawio)

---

## 1. System Overview & Strategic Context

```
                   ┌──────────────────────────────────────────────┐
                   │        State-Sponsored Jamming/Spoofing       │
                   └──────────────────────┬───────────────────────┘
                                          ▼
                   ┌──────────────────────────────────────────────┐
                   │    Zero-RF Decentralized Edge Localizer      │
                   │    Downward Camera + Offline Database        │
                   └──────────────────────┬───────────────────────┘
                                          ▼
                   ┌──────────────────────────────────────────────┐
                   │    NMEA $GPGGA / $GPRMC Over UART @ 115200    │
                   │    Transparent GPS Replacement for Pixhawk   │
                   └──────────────────────────────────────────────┘
```

> [!IMPORTANT]
> **Decentralized Edge localized guidance**: Operating entirely without GPS reception or telemetry dependencies on Pixhawk's EKF, the system computes coordinates via local image gradients and pushes standard NMEA streams directly to the flight controller.

### 1.1 Concurrency Pipeline Architecture

```mermaid
graph TD
    CAM[📹 Downward Camera] --> MAIN[⚡ Main Process <br/> VO Dead-Reckoning ~30 Hz]
    CAM --> Q[📬 mp.Queue maxsize=2]
    Q -->|Drops stale frames| BG[🎯 Background Process <br/> Parallel Matcher ~2-5 Hz]
    DB[(🗄️ Google Sat z=18 MBTiles)] --> BG
    BG -->|SharedCorrectionBuffer <br/> 10x float64| MAIN
    MAIN --> NMEA[📡 NMEA UART → Pixhawk]
    MAIN --> telemetry[📊 CSV Logs / UDP Telemetry]
```

---

## 2. Navigation State Machine

The system transitions between three discrete states:

```mermaid
stateDiagram-v2
    [*] --> BOOT: System Initialization
    BOOT --> DR: Armed Detected & Frame Received
    DR --> MAP_LOCK: Map Match Accepted (Conf ≥ 0.35, Inliers ≥ 12)
    MAP_LOCK --> DR: Lost > 90 Frames (~3s @ 30Hz)
    MAP_LOCK --> MAP_LOCK: Match Accepted
```

| State | HUD / Code | Trigger / Transition | Active Pipeline |
| :--- | :---: | :--- | :--- |
| **BOOT** | `NAV: BOOT` (Blue) | Initialization | Waiting for MAVLink armed state |
| **DR** | `NAV: DR` (Cyan) | Armed transition or Lock loss | Lucas-Kanade Optical Flow |
| **MAP_LOCK** | `NAV: MAP_LOCK` (Green) | Successful map match | VO anchored & Kalman drift reset |

> [!NOTE]
> **Altitude Safety Gate**: Map matching is locked off below **20 m** relative altitude (`--match-alt-min`) to prevent incorrect low-altitude matches.

---

## 3. Implementation Status Dashboard

Direct comparison of the research specifications against the active codebase:

| Feature / Upgrade | Status | Details |
| :--- | :---: | :--- |
| **Dual-Process Pipeline** | ✅ **INTEGRATED** | Uses `SharedCorrectionBuffer` (10 × float64) & `maxsize=2` Queue. |
| **Video Ingest Modes** | ✅ **INTEGRATED** | Async video streamer (live, drops frames) vs Sequential (offline). |
| **Grayscale Ingest** | ✅ **INTEGRATED** | Converts BGR input to single-channel gray to speed up matching. |
| **MBTiles TMS Coordinate Flip** | ✅ **INTEGRATED** | Inverts coordinate via `y_tms = (2**zoom - 1) - tile_y`. |
| **RANSAC normal validation** | ✅ **INTEGRATED** | Filters homographies for downward normal vectors ($n[2] > 0$). |
| **Kalman trajectory filter** | ✅ **INTEGRATED** | Smooths tracking coordinates and overrides state on lock. |
| **Region of Interest (ROI) Crop** | ❌ *PROPOSED* | dynamic central crop utilizing pitch/roll. |
| **SE2 Planar Optical Flow** | ❌ *PROPOSED* | `cv2.estimateAffinePartial2D()` to isolate scale/rotation. |
| **Yaw Alignment Optimization** | ❌ *PROPOSED* | Deterministic single-pass pre-rotation of tiles to save 75% GPU. |
| **AKAZE Fallback Upgrade** | ❌ *PROPOSED* | Replacing ORB+FLANN with AKAZE to avoid BRIEF JPEG bit-flips. |
| **Bootstrap Motion Gate (200m)** | ❌ *PROPOSED* | 200m bootstrap snap gate to correct early drift. |
| **ThreadPool Parallel Matcher** | ❌ *PROPOSED* | Running SP+LG, NCC, AKAZE, Edges simultaneously. |
| **MAVLink ARMED loop guard** | ❌ *PROPOSED* | Suspending threads until `MAV_MODE_FLAG_SAFETY_ARMED` is flagged. |
| **Pre-Flight Spatial Checker** | ❌ *PROPOSED* | `tools/check_bbox.py` to check seed boundaries on startup. |

---

## 4. Key Method Visualizations

### 4.1 Slippy vs. TMS Coordinate Layouts (INTEGRATED)

```
        SLIPPY (XYZ) LAYOUT                       TMS LAYOUT
  (0,0) ┌───────► +X (East)                 +Y ┌───────► +X (East)
        │                                   ▲  │
        │                                   │  │
        ▼ +Y (South)                        │  ▼ (0,0)
```
> [!IMPORTANT]
> The database queries require **TMS format**. Inside [mbtiles_store.py](file:///home/rizky/SYNCTHING/Python/gnss-competition-2026/rizky-program/UAV-GNSS/map_database/mbtiles_store.py), XYZ $Y$ is converted using:
> `y_tms = (1 << zoom) - 1 - y_xyz`

### 4.2 Proposed Concurrency Upgrade (PROPOSED)

Instead of evaluating algorithms sequentially, the proposed upgrade runs them in parallel:

```mermaid
graph LR
    Frame[Live Grayscale Frame] --> TP[ThreadPoolExecutor]
    TP --> SP[GPU: SuperPoint+LightGlue <br/> Weight: 3.0]
    TP --> NCC[Thread 1: NCC Template <br/> Weight: 2.0]
    TP --> AK[Thread 2: AKAZE+FLANN <br/> Weight: 1.5]
    TP --> ED[Thread 3: Canny Edges <br/> Weight: 0.8]
    SP & NCC & AK & ED --> GATE[Ensemble Voter & Gate]
    GATE --> LOCK[Fused Absolute Coordinate]
```

### 4.3 Proposed ROI Ingest Crop (PROPOSED)

```
  Original Frame (640x480)
  ┌──────────────────────────────────────────────┐
  │   Radial lens distortion / perspective tilt  │
  │        ┌────────────────────────────┐        │
  │        │  Dynamic Crop Area         │        │
  │        │   central nadir footprint  │        │
  │        │   (stabilized by IMU)      │        │
  │        └────────────────────────────┘        │
  │                                              │
  └──────────────────────────────────────────────┘
```

---

## 5. Visual Odometry Drift Analysis (2D LK Baseline)

Below is a benchmark showing error accumulation under pure 2D LK dead-reckoning (without map locks or SE2 looming compensation):

```
Error (m)
  140 ┼                                      * (129.45m)
  120 ┼                                                 * (102.59m)
  100 ┼
   80 ┼
   60 ┼                       * (58.18m)
   40 ┼
   20 ┼             * (21.06m)
    0 ┼──* (0m)
      └──┼──────────┼─────────┼──────────────┼──────────┼───► Time
         0s        18s       38s            153s       308s
```

* **0s** (Frame 1): Starting point, error is **0.00 m**.
* **18s** (Frame 567): Climb phase, looming errors accumulate -> **21.06 m** error.
* **38s** (Frame 1147): Extended VO tracking without locks -> **58.18 m** error.
* **153s** (Frame 4627): Peak accumulated error -> **129.45 m** error.
* **308s** (Frame 9267): Return-to-home path -> **102.59 m** error.

## 6. Error Progression & Accuracy Improvements

Over the course of development and tuning, the system's positional accuracy has improved dramatically from several kilometers of error down to sub-50-meter accuracy.

### 6.1 Phase 1: High Initial Error ( > 5 km)
- **Log File:** `flight_20260616_142250.html`
- **Max Error:** ~7.5 km (7514.11 m)
- **Cause:** Initially, the system suffered from unbounded drift in the Visual Odometry (VO) due to lack of altitude compensation and scale factor errors. Without successful map locking, the dead-reckoning trajectory diverged rapidly.
- **Snapshot / Flight Path:** Check `flight_20260616_142250.html` for the flight path visualization demonstrating the diverging trajectory.

### 6.2 Phase 2: Moderate Error (~1 km - 2 km)
- **Log File:** `chiayi_test_run_fixed.html` / `flight_20260617_001848.html`
- **Max Error:** ~1.9 km (1896 - 1990 m)
- **Cause:** After integrating basic SuperPoint+LightGlue map matching, the error was bounded, but infrequent map locks (due to strict thresholding and single-scale matching) caused the VO to accumulate drift between successful anchors.
- **Snapshot / Flight Path:** Check `chiayi_test_run_fixed.html` for the flight path visualization showing partial corrections but large drift segments.

### 6.3 Phase 3: High Precision ( < 50 m )
- **Log File:** `flight_20260624_090900.html` / `benchmark_20260624_004940_fov70_vo.html`
- **Max Error:** ~22.50 m - 23.07 m
- **Cause:** With the introduction of multi-scale database search, robust RANSAC normal validation, Kalman trajectory filtering, and dynamic FoV handling, the system can continuously anchor the VO track to the map. The error is now consistently bounded below 50m, even during extended GNSS-denied segments.
- **Snapshot / Flight Path:** Check `flight_20260624_090900.html` for the final optimized flight path visualization demonstrating tight tracking against ground truth.

---

## 7. Running the System

### 7.1 Setup

```bash
cd UAV-GNSS
python3 -m venv .venv-gnss && source .venv-gnss/bin/activate
pip install -r requirements.txt
```

### 7.2 Execution Commands

```bash
# Deterministic Offline Video Testing
python main.py --source VIDEO.mkv --srt TELEM.srt --db map.mbtiles --display --export-html

# Live Camera Mode on Companion Computer
python main.py --source 0 --db map.mbtiles --serial /dev/ttyUSB0 --seed-lat 23.724 --seed-lon 120.374
```

---

## 8. Module Directory Reference

```
UAV-GNSS/
├── main.py                          ← Orchestrator (live/offline)
├── config.py                        ← Constants (crop, thresholds, ports)
├── pipeline_diagram.drawio          ← Architecture drawing
│
├── vision_pipeline/                 ← Core Algorithms
│   ├── camera_model.py              ← CameraTransform projection [INTEGRATED]
│   ├── visual_odometry.py           ← LK optical flow [INTEGRATED]
│   ├── superpoint_matcher.py        ← SuperPoint extractor [INTEGRATED]
│   ├── multi_db_search.py           ← Search coordinator [INTEGRATED]
│   ├── composite_matcher.py         ← Parallel fallback matcher [INTEGRATED]
│   ├── homography.py                ← RANSAC homography checker [INTEGRATED]
│   └── preprocessor.py              ← Dynamic crop / mask [INTEGRATED]
│
├── map_database/                    ← MBTiles SQLite reader & Math
├── nmea_output/                     ← Serial injection to Pixhawk
└── tools/                           ← DB builders & verification utilities
```
