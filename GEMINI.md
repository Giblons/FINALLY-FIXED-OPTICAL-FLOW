# VGPS — Visual GPS UAV Navigation System
# Gemini CLI Build Prompt
# Usage: gemini < GEMINI.md   OR   gemini --prompt GEMINI.md

---

## YOUR ROLE

You are a senior embedded systems engineer. Build a complete, production-ready Python
system called **VGPS** (Visual GPS) that replaces jammed GNSS signals on a UAV using
only a downward-facing camera and an offline satellite map database.

Execute in phases. After EACH phase: show the files created, run a syntax check
(`python -m py_compile <file>`), then ask for confirmation before the next phase.

---

## KNOWN BUGS — MUST FIX (from previous broken implementations)

```
BUG-1  SINGLE TILE DEADLOCK
       System uses the same map tile every frame. Dynamic radius search never expands.
       Root cause: on_match_failure() doesn't actually change the candidate tile set.
       Fix: radius MUST increment on every failure. Candidate list MUST differ per frame.

BUG-2  ZERO FEATURE MATCHES (CONF always 0.000)
       Camera is oblique (angled), satellite tile is nadir (straight down).
       Standard AKAZE/ORB cannot bridge this gap without perspective correction.
       Also: HSV mask removes >70% of frame including roads and concrete.
       Fix: warp frame to approximate nadir BEFORE feature extraction.
            Only mask uniform featureless blobs. If mask removes >50%, disable it.

BUG-3  WRONG COUNTRY COORDINATES
       On match failure, system outputs LAT: -7.25 LON: 110.49 (Indonesia).
       The flight area is Taiwan (~23.73°N, 120.37°E).
       Fix: last_lat / last_lon are ONLY written on confirmed match or reliable LK track.
            NEVER written from tile centers or failed match results.

BUG-4  772ms LATENCY
       Feature extraction runs inside the tile candidate loop (re-extracts every tile).
       Fix: extract live frame keypoints ONCE outside the tile loop.
            Pre-cache satellite tile keypoints at startup.
```

---

## ARCHITECTURE — DUAL PIPELINE

```
HIGH FREQUENCY (every frame, ~20-30 Hz)
  Live frame → LK Optical Flow → pixel displacement → dead-reckoning lat/lon delta
  + Depth Anything V2 (small/quantized) → scale recovery → real metres per pixel

LOW FREQUENCY (every N frames or on LK drift)
  Live frame → perspective warp → semantic mask → SuperPoint keypoints
  ↓
  Dynamic tile search (2x2 grid expanding) → SuperGlue matching (0.7 threshold)
  ↓
  RANSAC homography → lat/lon coordinate → anchors LK dead-reckoning

OUTPUT
  Confirmed lat/lon → $GPGGA + $GPRMC NMEA strings → UART → Pixhawk GPS port
  Confirmed lat/lon → binary telemetry packet → display HUD
```

---

## FILE STRUCTURE — CREATE ALL OF THESE

```
vgps/
├── GEMINI.md                     ← this file (do not overwrite)
├── main.py                       ← orchestrator
├── config.py                     ← all constants
│
├── database/
│   ├── __init__.py
│   ├── mbtiles_reader.py         ← ONLY file allowed to use sqlite3
│   ├── osm_semantic.py           ← OSM vector → semantic colour mask raster
│   └── tile_math.py              ← Web Mercator ↔ lat/lon math
│
├── matching/
│   ├── __init__.py
│   ├── frame_warper.py           ← oblique→nadir perspective correction
│   ├── rotation_search.py        ← brute-force 0°/90°/180°/270° heading finder
│   ├── preprocessor.py           ← conservative HSV masking + CLAHE
│   ├── tile_searcher.py          ← dynamic 2x2→NxN grid expansion (BUG-1 fix)
│   ├── superpoint_matcher.py     ← SuperPoint keypoint extraction
│   ├── superglue_matcher.py      ← SuperGlue GNN matching (0.7 threshold)
│   ├── fallback_matcher.py       ← AKAZE+ORB ensemble (CPU fallback)
│   └── homography.py             ← coordinate extraction + validation
│
├── tracking/
│   ├── __init__.py
│   ├── lk_tracker.py             ← Lucas-Kanade optical flow dead reckoning
│   └── depth_estimator.py        ← Depth Anything V2 scale recovery
│
├── telemetry/
│   ├── __init__.py
│   ├── nmea_builder.py           ← $GPGGA + $GPRMC sentence builder
│   ├── packet_encoder.py         ← binary telemetry packet (0x7E...)
│   └── serial_output.py          ← optional UART output to Pixhawk
│
├── visualization/
│   ├── __init__.py
│   └── hud.py                    ← split-screen OpenCV HUD
│
├── utils/
│   ├── __init__.py
│   ├── geo_math.py               ← haversine, bearing, speed
│   └── logger.py                 ← CSV flight log
│
└── tools/
    ├── inspect_mbtiles.py        ← DIAGNOSTIC: verify DB covers flight area
    ├── verify_tile_math.py       ← DIAGNOSTIC: verify TMS Y-flip is correct
    ├── build_osm_semantic.py     ← offline: render OSM → semantic colour tiles
    └── export_kml.py             ← export flight path to Google Earth KML
```

---

## PHASE 1 — CONFIG + DIAGNOSTICS

### `config.py`

```python
# ── VIDEO ─────────────────────────────────────────────────────────────────────
VIDEO_PATH           = "down1.mp4"          # your flight footage
FRAME_SKIP           = 1
RESIZE_W             = 640
RESIZE_H             = 640

# ── DATABASE ──────────────────────────────────────────────────────────────────
MBTILES_SATELLITE    = "map.mbtiles"        # satellite imagery tiles
MBTILES_OSM          = "osm_semantic.mbtiles"  # pre-rendered OSM semantic tiles
USE_OSM_SEMANTIC     = True                 # blend semantic + satellite matching
ZOOM_LEVEL           = 18
TILE_SIZE_PX         = 256

# ── FLIGHT AREA PRIOR ─────────────────────────────────────────────────────────
# Yunlin County, Taiwan. Update to match YOUR video's actual location.
# Run tools/inspect_mbtiles.py first to confirm these coords are in your DB.
INITIAL_LAT          = 23.7304096
INITIAL_LON          = 120.3705503
INITIAL_ALT_M        = 10.0
INITIAL_HEADING_DEG  = 0.0

# ── CAMERA ───────────────────────────────────────────────────────────────────
CAMERA_FOV_DEG       = 90.0
CAMERA_TILT_DEG      = 0.0     # 0 = straight down. Set >0 if camera is angled.
# Intrinsic calibration (set from your actual camera calibration if available)
CAMERA_MATRIX        = None    # np.array([[fx,0,cx],[0,fy,cy],[0,0,1]]) or None
DIST_COEFFS          = None    # distortion coefficients or None

# ── DYNAMIC TILE SEARCH ───────────────────────────────────────────────────────
SEARCH_RADIUS_INIT   = 1       # 3x3 = 9 tiles
SEARCH_RADIUS_MAX    = 5       # 11x11 = 121 tiles
SEARCH_RADIUS_STEP   = 1       # expand by 1 per failed frame
STUCK_FRAMES_LIMIT   = 5       # force expand if same tile wins weakly N times

# ── SUPERGLUE MATCHING ────────────────────────────────────────────────────────
SUPERGLUE_CONFIDENCE = 0.7     # strict threshold — reject anything below this
SUPERGLUE_WEIGHTS    = "indoor"  # "indoor" or "outdoor"
SUPERPOINT_WEIGHTS   = "superpoint_v1.pth"  # path to weights file
USE_SUPERGLUE        = True    # False → fall back to AKAZE+ORB (CPU only)

# ── FALLBACK MATCHING (AKAZE+ORB) ────────────────────────────────────────────
FALLBACK_CONFIDENCE  = 0.20    # lower threshold for fallback matcher
FALLBACK_MIN_INLIERS = 6
RANSAC_THRESH        = 10.0    # pixels — loose for cross-view
MULTI_SCALE_FACTORS  = [0.75, 1.0, 1.25]

# ── ROTATION SEARCH ──────────────────────────────────────────────────────────
ROTATION_SEARCH_ENABLED = True      # try 0°, 90°, 180°, 270° to find heading
ROTATION_ANGLES         = [0, 90, 180, 270]  # degrees
ROTATION_SEARCH_INTERVAL = 30       # run rotation search every N frames

# ── HSV MASK — CONSERVATIVE ───────────────────────────────────────────────────
# Only mask uniform featureless regions. Roads/buildings/concrete = KEEP.
MASK_WATER_LOWER     = (95,  60,  60)
MASK_WATER_UPPER     = (130, 255, 255)
MASK_SKY_LOWER       = (90,  0,   200)
MASK_SKY_UPPER       = (130, 60,  255)
MASK_MAX_COVERAGE    = 0.50    # disable mask if it removes >50% of frame

# ── DEPTH ANYTHING V2 ────────────────────────────────────────────────────────
USE_DEPTH_ESTIMATION = True
DEPTH_MODEL_SIZE     = "small"      # "small" for SBC edge deployment
DEPTH_USE_FP16       = False        # True if GPU available (66% speedup)
DEPTH_UPDATE_INTERVAL = 5           # run depth every N frames (heavy)

# ── OPTICAL FLOW (LK) ────────────────────────────────────────────────────────
LK_MAX_CORNERS       = 300
LK_QUALITY           = 0.01
LK_MIN_DIST          = 7
LK_WIN_SIZE          = (21, 21)
LK_MAX_LEVEL         = 3
LK_MIN_POINTS        = 5
LK_MAX_CONSECUTIVE   = 60          # mark UNRELIABLE after this many LK frames

# ── TELEMETRY / NMEA ─────────────────────────────────────────────────────────
SERIAL_PORT          = None         # "/dev/ttyUSB0" for real hardware
SERIAL_BAUD          = 115200
FAKE_SAT_COUNT       = 12
FAKE_HDOP            = 0.8

# ── OUTPUT ───────────────────────────────────────────────────────────────────
SHOW_DISPLAY         = True
RECORD_OUTPUT        = True
OUTPUT_VIDEO_PATH    = "processed_flight.mp4"
LOG_CSV_PATH         = "flight_log.csv"
TILE_LRU_CACHE_SIZE  = 512
KP_CACHE_ENABLED     = True
```

### `tools/inspect_mbtiles.py`

Implement a CLI diagnostic tool. When run:
```
python tools/inspect_mbtiles.py --mbtiles map.mbtiles --zoom 18 \
    --lat 23.7304 --lon 120.3706
```

Output:
```
══════════════════════════════════════════════════
MBTILES INSPECTION REPORT
══════════════════════════════════════════════════
File           : map.mbtiles  (234.7 MB)
Zoom levels    : [16, 17, 18]
Zoom 18 tiles  : 4,096

Coverage at zoom 18:
  North  : 23.8012°N    South : 23.6234°N
  East   : 120.4512°E   West  : 120.2891°E

INITIAL COORDINATE CHECK: lat=23.7304, lon=120.3706
  Slippy:  tx=217369  ty_slippy=110876
  TMS:     tx=217369  ty_tms=151267
  TMS Y-flip: (2^18 - 1) - 110876 = 151267
  Tile in DB (TMS): YES ✓
  Saved sample : debug_initial_tile.jpg  ← OPEN AND VERIFY THIS LOOKS LIKE TAIWAN
══════════════════════════════════════════════════
```

If tile NOT found: print nearest tile that does exist + distance in metres.
Save two debug images: one with TMS flip, one without, so user can verify visually.

### `tools/verify_tile_math.py`

```
python tools/verify_tile_math.py
```

Step-by-step verification of the tile math formula:
- Input: lat=23.7304096, lon=120.3705503, zoom=18
- Print each formula step
- Print PASS/FAIL for each
- Fetch that tile from the mbtiles file
- Save as verify_sample.jpg
- Print: "If verify_sample.jpg shows Taiwan farmland/roads → math is CORRECT"

---

## PHASE 2 — DATABASE LAYER

### `database/tile_math.py`

Implement these functions with full docstrings and worked Taiwan examples:

```python
def lat_lon_to_tile(lat, lon, zoom) -> tuple[int, int]:
    """
    Slippy Map tile coordinates. Y=0 at NORTH pole.
    Example: 23.7304°N, 120.3706°E, zoom=18 → (217369, 110876)
    """

def slippy_to_tms_y(ty_slippy, zoom) -> int:
    """
    TMS Y-flip for .mbtiles SQL queries. Y=0 at SOUTH.
    MANDATORY before every database query.
    Formula: tms_y = (2**zoom - 1) - ty_slippy
    Example zoom=18: 110876 → 151267
    """

def tile_bounds(tx, ty_slippy, zoom) -> dict:
    """{'north', 'south', 'east', 'west'} in decimal degrees."""

def pixel_to_lat_lon(px, py, tx, ty_slippy, zoom) -> tuple[float, float]:
    """Map tile pixel (0–255, 0–255) to WGS84. (0,0) = NW corner."""

def tiles_in_radius(cx, cy, radius) -> list[tuple[int,int]]:
    """All tiles within Chebyshev distance, sorted nearest-first."""

def haversine_m(lat1, lon1, lat2, lon2) -> float:
    """Great-circle distance in metres."""

def bearing_deg(lat1, lon1, lat2, lon2) -> float:
    """True bearing in degrees (0=North, 90=East)."""
```

### `database/mbtiles_reader.py`

RULES:
- ONLY file that may `import sqlite3`
- All other files access tiles through this class
- TMS Y-flip applied internally — callers always use slippy coordinates

```python
class MBTilesReader:
    def open(self): ...           # WAL mode, verify schema
    def startup_check(self, lat, lon, zoom): ...
    # CRITICAL: test query initial coords WITH TMS flip
    # Save debug_tile_TMS.jpg and debug_tile_NO_flip.jpg
    # Raise RuntimeError with instructions if nothing found
    def get_tile(self, tx, ty_slippy) -> np.ndarray | None: ...
    # Apply TMS flip internally. LRU cache 512 tiles.
    def tile_exists(self, tx, ty_slippy) -> bool: ...
    def get_coverage_bounds(self) -> dict: ...
    def close(self): ...
```

### `database/osm_semantic.py`

Implement OSM semantic mask generation based on the PDF specification:

```python
"""
Rasterises OSM vector data into semantic colour masks:
  Buildings  → RED   (255, 0, 0)   ← rich structural features
  Roads      → GREY  (128,128,128) ← rich linear features
  Farmland   → GREEN (0, 255, 0)   ← featureless, deprioritise
  Water      → BLUE  (0, 0, 255)   ← mask out completely
  Other      → WHITE (255,255,255) ← neutral

Allows the matcher to FOCUS on red/grey pixels (buildings + roads)
and IGNORE green/blue pixels (farmland + water).
This prevents homography degeneration on repetitive rice-field textures.
"""

class OSMSemanticReader:
    """
    Reads pre-rendered OSM semantic .mbtiles (created by tools/build_osm_semantic.py).
    Returns colour-coded semantic masks for each tile.
    """
    def get_semantic_mask(self, tx, ty_slippy) -> np.ndarray | None:
        """
        Return (256,256,3) BGR semantic mask for tile.
        Returns None if OSM tile not available (fallback to satellite only).
        """

    def get_structural_mask(self, tx, ty_slippy) -> np.ndarray | None:
        """
        Return binary mask where 255 = structural features (roads + buildings).
        Used to restrict keypoint extraction to feature-rich regions.
        """

def blend_satellite_with_semantic(satellite: np.ndarray,
                                   semantic: np.ndarray,
                                   alpha: float = 0.3) -> np.ndarray:
    """
    Blend satellite image with semantic overlay.
    alpha=0 → pure satellite, alpha=1 → pure semantic.
    """
```

---

## PHASE 3 — MATCHING PIPELINE

### `matching/frame_warper.py` — CRITICAL BUG-2 FIX

```python
"""
Corrects oblique drone camera toward approximate nadir perspective.
Without this, cross-view matching fails completely because:
  - Drone frame: low-altitude, angled/oblique view
  - Satellite tile: extreme altitude, perfectly vertical nadir
  Standard AKAZE/ORB cannot bridge this geometric gap.
"""

def warp_to_nadir(frame_bgr, tilt_deg, heading_deg=0.0) -> tuple[np.ndarray, np.ndarray]:
    """
    Apply projective warp to simulate straight-down camera view.
    If tilt_deg < 1.0: return unchanged frame (already nadir).
    Returns: (warped_frame, 3x3_warp_matrix)
    """

def rotate_to_north_up(frame_bgr, heading_deg) -> np.ndarray:
    """
    Rotate frame so north is always at the top.
    Satellite tiles always have north up.
    Heading=180° means drone flies south → frame is upside down → rotate 180°.
    """

def prepare_frame(frame_bgr, heading_deg=0.0) -> tuple[np.ndarray, np.ndarray]:
    """Full pipeline: warp → rotate. Returns (corrected_frame, warp_matrix)."""
```

### `matching/rotation_search.py` — HEADING DISCOVERY (from PDF)

```python
"""
Brute-force rotation invariance to find true drone heading.
Because no compass is available, try all 4 cardinal orientations.
The rotation with the highest SuperGlue confidence = true heading.

From the PDF:
  'rotating the incoming UAV video frame at fixed 90-degree intervals
   (0°, 90°, 180°, 270°) and executing the SuperGlue matching pipeline
   against the map tile for each orientation. The orientation that returns
   the highest number of valid correspondences dictates the drone's true
   heading relative to North.'
"""

def find_heading_by_rotation(
    live_frame: np.ndarray,
    tile_img: np.ndarray,
    matcher,                    # SuperGlue or fallback matcher
    angles: list = [0, 90, 180, 270]
) -> tuple[float, float, np.ndarray]:
    """
    Try each rotation of live_frame against tile_img.
    Returns: (best_heading_deg, best_confidence, best_H)
    """

def rotate_frame(frame, angle_deg) -> np.ndarray:
    """Rotate frame by angle_deg clockwise. Preserve frame size."""
```

### `matching/preprocessor.py` — CONSERVATIVE MASKING

```python
"""
IMPORTANT: Conservative masking only.
Roads, concrete, buildings, field edges → KEEP (do not mask).
Only mask: uniform water surfaces, clear sky, large featureless blobs.

Safety rule: if mask removes >MASK_MAX_COVERAGE of frame → disable mask.
"""

def create_mask(frame_bgr) -> tuple[np.ndarray, float, bool]:
    """
    Returns: (mask_255=valid_0=masked, removed_fraction, mask_disabled)
    Logs warning if mask disabled due to over-coverage.
    Only masks large blobs (>2% of frame area) to avoid masking road stripes.
    """

def apply_semantic_filter(frame_bgr, semantic_mask) -> np.ndarray:
    """
    If OSM semantic mask available: restrict feature extraction
    to roads (grey) and buildings (red) only.
    Ignore farmland (green) and water (blue).
    Returns filtered frame with non-structural areas zeroed.
    """

def enhance_contrast(frame_bgr) -> np.ndarray:
    """CLAHE on L channel. clipLimit=2.0, tileGridSize=(8,8)."""

def preprocess_live(frame_bgr, heading_deg=0.0) -> tuple[np.ndarray, np.ndarray, dict]:
    """Resize → warp_to_nadir → enhance_contrast → create_mask. Returns (frame, mask, diag)."""

def preprocess_tile(tile_bgr) -> np.ndarray:
    """Resize → enhance_contrast only. No masking for satellite tiles."""
```

### `matching/tile_searcher.py` — BUG-1 FIX

```python
"""
Dynamic tile search with guaranteed radius expansion.

BUG-1 CONTRACT (must be provably satisfied):
  - After on_match_failure(): self._radius > previous self._radius (or at max)
  - get_candidates() with new radius MUST return different tiles than before
  - Log the candidate list for first 20 frames to prove this works
  - on_match_failure() MUST NOT update last_lat or last_lon (BUG-3 fix)
"""

class TileSearcher:
    def __init__(self, reader, initial_lat, initial_lon, zoom): ...

    def get_candidates(self) -> list[tuple[int,int]]:
        """
        Return tile list for current radius filtered by DB existence.
        LOG: "[SEARCH] r={} center=({},{}) candidates={} in DB"
        This log line proves BUG-1 is fixed (radius changes after failures).
        """

    def on_match_success(self, tx, ty, lat, lon):
        """Update center. Reset radius. Reset failure counters."""

    def on_weak_match(self, tx, ty):
        """
        Best candidate found but below threshold.
        Track if SAME tile wins weakly N times → force radius expand.
        """

    def on_match_failure(self):
        """
        Expand radius. DO NOT touch last_lat/last_lon. (BUG-3 fix)
        LOG: "[FAIL] failures={} radius {}→{}"
        """

    @property
    def confirmed_lat(self) -> float: ...
    @property
    def confirmed_lon(self) -> float: ...
    @property
    def current_radius(self) -> int: ...
    @property
    def is_locked(self) -> bool: ...
```

### `matching/superpoint_matcher.py`

```python
"""
SuperPoint keypoint detector.
Loads pretrained weights from SUPERPOINT_WEIGHTS path.
Falls back to AKAZE if weights file not found.
"""

class SuperPointMatcher:
    def __init__(self, weights_path=None, use_gpu=False): ...

    def extract(self, image_gray: np.ndarray) -> dict:
        """
        Returns {'keypoints': tensor, 'descriptors': tensor, 'scores': tensor}
        or None if fewer than 4 keypoints found.
        """
```

### `matching/superglue_matcher.py`

```python
"""
SuperGlue GNN-based keypoint matcher.
Implements the 0.7 confidence threshold from the PDF specification.

From PDF:
  'The confidence level must be hardcoded to a minimum threshold of 0.7.
   Any map match returning a confidence below 0.7 is automatically rejected,
   and the system defaults to relative dead reckoning.'
"""

class SuperGlueMatcher:
    def __init__(self, weights='indoor', use_gpu=False): ...

    def match(self, sp_features_live: dict,
              sp_features_tile: dict) -> dict:
        """
        Returns {'matches0': tensor, 'matching_scores0': tensor, 'confidence': float}
        """

    def compute_homography(self, matches_dict,
                           kp_live, kp_tile) -> tuple[float, np.ndarray|None]:
        """
        Filter matches by SUPERGLUE_CONFIDENCE (0.7).
        Run RANSAC on filtered matches.
        Returns: (confidence_score, H_matrix_or_None)
        LOG: "[SG] conf={:.3f} matched={} inliers={} → PASS/FAIL"
        """
```

### `matching/fallback_matcher.py`

```python
"""
AKAZE + ORB ensemble. Used when SuperGlue weights unavailable.
Implements multi-scale matching at 0.75x, 1.0x, 1.25x tile scales.
Pre-caches tile keypoints at startup (BUG-4 latency fix).
"""

class FallbackMatcher:
    def __init__(self): ...

    def extract(self, img, mask=None) -> dict | None:
        """AKAZE + ORB. Returns None if <4 total keypoints."""

    def precompute_tile_kps(self, tx, ty, tile_img) -> None:
        """Cache tile keypoints at startup. Never re-extract during loop."""

    def match_live_to_tile(self, live_feat, tile_img, tx, ty) -> tuple[float, np.ndarray|None]:
        """
        Multi-scale matching. Try MULTI_SCALE_FACTORS.
        For each scale: extract tile kps (or use cache at 1.0x) → match → RANSAC.
        Return best (confidence, H) across all scales.
        BUG-4 FIX: live features are passed in, NOT extracted here.
        """
```

### `matching/homography.py`

```python
"""
Coordinate extraction from homography matrix.

Uses linear offset formulation from PDF:
  lat_i  = lat_imap  + ρ_m * (u_c_img_map - u_c_map)
  long_i = long_imap + ρ_m * (v_c_img_map - v_c_map)

Where ρ_m = degrees per pixel (computed from tile bounds + tile size).
"""

def validate_H(H) -> bool:
    """
    Reject degenerate homographies.
    det(H) must be in (0.05, 20.0).
    condition number must be < 1e7.
    """

def extract_position(H, frame_h, frame_w, tx, ty,
                     last_lat, last_lon,
                     pitch_deg=0.0, roll_deg=0.0, alt_m=10.0) -> tuple|None:
    """
    1. Attitude-compensate frame center pixel using pitch/roll/FOV.
    2. Apply H: perspectiveTransform(center_pt, H) → tile pixel.
    3. pixel_to_lat_lon(tile_px, tile_py, tx, ty, zoom) → (lat, lon).
    4. Sanity check: reject if jump > 2000m from last_lat/last_lon.
    Returns (lat, lon) or None.
    """
```

---

## PHASE 4 — TRACKING + SCALE

### `tracking/lk_tracker.py`

```python
"""
Lucas-Kanade sparse optical flow for dead-reckoning between matches.
Scale factor from Depth Anything V2 converts pixel displacement → metres.

From PDF:
  'OpenCV's Lucas-Kanade optical flow (cv2.calcOpticalFlowPyrLK)
   as the primary dead-reckoning system running at 20-30 Hz.'
"""

class LKTracker:
    LK_CONSECUTIVE_LIMIT = 60   # from config

    def initialize(self, frame_gray, lat, lon, alt_m, scale_m_per_px=None): ...

    def track(self, prev_gray, curr_gray, alt_m,
              fov_deg, scale_m_per_px=None) -> tuple[float,float,float,bool]:
        """
        Compute pixel displacement of tracked features.
        Convert to metres using:
          scale = scale_m_per_px OR (2*alt*tan(fov/2)) / frame_width
        Apply delta to last known lat/lon.
        Returns (lat, lon, confidence, is_reliable).
        is_reliable=False after LK_CONSECUTIVE_LIMIT frames.
        """

    def reset(self): ...
    def reinitialize(self, frame_gray, lat, lon, alt_m): ...
```

### `tracking/depth_estimator.py`

```python
"""
Depth Anything V2 monocular depth estimation for scale recovery.

From PDF:
  'Bytedance's Depth Anything V2 predicts relative depth maps from a
   single RGB image, allowing the system to mathematically recover
   the missing scale.'
  'Implementing DepthAnythingV2-Small and applying FP16 quantization
   yields up to a 66% speed improvement on edge devices.'

Scale recovery method:
  1. Run Depth Anything V2 on live frame → relative depth map.
  2. Sample depth values from detected flat ground regions.
  3. Use known camera FOV + image height to compute:
     metres_per_pixel = (ground_depth_relative * alt_m) / median_ground_depth
  4. Return scale factor for LK tracker.

If model unavailable: return fallback scale from altitude + FOV only.
"""

class DepthEstimator:
    def __init__(self, model_size='small', use_fp16=False): ...

    def load(self) -> bool:
        """
        Attempt to load Depth Anything V2 model.
        Return False if model files not found (enables graceful fallback).
        Log: "[DEPTH] Model loaded" or "[DEPTH] Model not found, using altitude fallback"
        """

    def estimate_scale(self, frame_bgr, alt_m, fov_deg) -> float:
        """
        Returns metres_per_pixel for current frame.
        Falls back to geometric estimate if model not loaded:
          fallback = (2 * alt_m * tan(fov_rad/2)) / frame_width
        """
```

---

## PHASE 5 — TELEMETRY + OUTPUT

### `telemetry/nmea_builder.py`

```python
"""
Builds NMEA 0183 sentences for Pixhawk GPS injection.
The SBC outputs these over UART, making the Pixhawk believe it has GPS.

From PDF:
  'The final calculated WGS84 Latitude and Longitude are packaged into
   synthetic NMEA 0183 GPS strings ($GPGGA and $GPRMC).'
"""

def decimal_to_nmea(decimal_deg, is_lat) -> tuple[str, str]:
    """
    Convert decimal degrees to DDDMM.MMMM format + hemisphere.
    lat=23.7304 → ('2343.8246', 'N')
    lon=120.3706 → ('12022.2360', 'E')
    """

def xor_checksum(sentence_body) -> str:
    """XOR all chars between $ and *. Return 2-char hex."""

def build_gpgga(lat, lon, alt_m, utc_time=None) -> str:
    """
    $GPGGA sentence. Hardcode: quality=1, sats=12, HDOP=0.8.
    Includes valid XOR checksum and CRLF terminator.
    """

def build_gprmc(lat, lon, speed_knots, heading_deg, utc_time=None) -> str:
    """
    $GPRMC sentence. Status=A (active). Includes checksum + CRLF.
    """
```

### `telemetry/packet_encoder.py`

```python
"""
Binary telemetry packet matching existing system format (0x7E...).
"""

def encode_packet(lat, lon, alt_m, heading_deg,
                  speed_ms, confidence, status_flags) -> bytes:
    """
    19-byte packet:
      [0]    0x7E  sync
      [1]    0x0D  type
      [2-5]  lat * 1e7 as int32 little-endian
      [6-9]  lon * 1e7 as int32 little-endian
      [10-11] alt_cm uint16
      [12-13] heading_cdeg uint16
      [14]   speed_10x uint8
      [15]   confidence_255 uint8
      [16]   status_flags uint8
      [17]   XOR checksum bytes[1:17]
      [18]   0xAC end
    """
```

### `visualization/hud.py`

```python
"""
Split-screen HUD matching the style shown in screenshots.

Layout:
┌──────────────────────┬──────────────────────┐
│  LIVE FRAME          │  SATELLITE TILE       │
│  (green mask overlay)│  (matched tile)       │
│  feature matches     │  feature matches      │
│  drawn across both   │  drawn across both    │
└──────────────────────┴──────────────────────┘
│ STATUS LINE (colour-coded)                   │
│ ESTIMATED LAT: xx.xxxxxx                     │
│ ESTIMATED LON: xxx.xxxxxx                    │
│ ALT: x.xm | HEADING: xxx.x° | RADIUS: x     │
│ INLIERS: xx | CONF: 0.xxx | FRAME: xxxx      │
│ LATENCY: xxx.x ms | ENGINE: SuperGlue/AKAZE  │
│ GOOGLE MAPS: https://maps.google.com?q=xx,xx │
│ TX TELEMETRY PACKET: 0x7E0D...               │
└──────────────────────────────────────────────┘

Status colours:
  "TERRAIN MATCH LOCK: ACTIVE"           → bright GREEN
  "TERRAIN MATCH: ACQUIRING SEARCH..."   → YELLOW
  "TERRAIN LOCK LOSS: (LK FALLBACK)"    → ORANGE
  "STATUS: SEARCHING"                    → RED (flashing every 15 frames)
  "TERRAIN LOCK LOSS: UNRELIABLE"       → RED solid
"""

class HUD:
    def render(self, live_frame, satellite_tile, mask, status,
               lat, lon, alt_m, heading_deg, inlier_count, confidence,
               frame_number, tx_count, search_radius, latency_ms,
               packet, engine_name, mask_diag) -> np.ndarray:
        """Returns single BGR frame ready for cv2.imshow / VideoWriter."""
```

---

## PHASE 6 — MAIN ORCHESTRATOR

### `main.py`

```python
#!/usr/bin/env python3
"""
VGPS — Visual GPS System (Pure Vision UAV Navigation)
Usage:
  python main.py                          # use config.py defaults
  python main.py --video clip.mp4
  python main.py --mbtiles area.mbtiles
  python main.py --no-display --headless  # for SBC deployment
  python main.py --skip-depth             # disable Depth Anything V2
"""
```

STARTUP SEQUENCE (in this exact order):
```
1.  Parse CLI arguments
2.  Setup logging (file + console, INFO level)
3.  MBTilesReader.open() + startup_check(INITIAL_LAT, INITIAL_LON, ZOOM_LEVEL)
    → ABORT with clear message if initial tile not in DB
    → Print: "Run python tools/inspect_mbtiles.py to diagnose"
4.  OSMSemanticReader.open() if MBTILES_OSM exists (optional, non-fatal if missing)
5.  TileSearcher(reader, INITIAL_LAT, INITIAL_LON, ZOOM_LEVEL)
6.  IF USE_SUPERGLUE and weights exist:
      Load SuperPointMatcher + SuperGlueMatcher
      engine_name = "SuperPoint+SuperGlue"
    ELSE:
      Load FallbackMatcher (AKAZE+ORB)
      engine_name = "AKAZE+ORB (fallback)"
      Log: "[WARN] SuperGlue weights not found. Using AKAZE+ORB fallback."
7.  DepthEstimator.load() (non-fatal if model missing)
8.  LKTracker()
9.  HUD(), CSVLogger()
10. VideoCapture(VIDEO_PATH)
11. Pre-cache tile keypoints for initial search area
    (FallbackMatcher.precompute_tile_kps for all tiles in SEARCH_RADIUS_MAX)
12. Log: "[STARTUP] All systems ready. Engine: {engine_name}"
```

MAIN LOOP (BUG-3 CONTRACT: last_lat/last_lon written ONLY in 2 places):
```python
# ── STATE ─────────────────────────────────────────────────────────────────────
# BUG-3 FIX: initialize to ACTUAL flight area, not (0,0) or Indonesia
last_lat   = INITIAL_LAT    # 23.7304096 (Taiwan)
last_lon   = INITIAL_LON    # 120.3705503
last_alt   = INITIAL_ALT_M
heading    = INITIAL_HEADING_DEG
scale_mpp  = None           # metres per pixel (from depth estimator)
prev_gray  = None
lk_frames  = 0
tx_count   = 0
frame_num  = 0
rotation_heading = INITIAL_HEADING_DEG  # updated by rotation search

while True:
    t0 = time.perf_counter()
    ret, frame = cap.read()
    if not ret: break
    frame_num += 1

    # ── DEPTH (every DEPTH_UPDATE_INTERVAL frames) ────────────────────────────
    if USE_DEPTH_ESTIMATION and frame_num % DEPTH_UPDATE_INTERVAL == 0:
        scale_mpp = depth_est.estimate_scale(frame, last_alt, CAMERA_FOV_DEG)

    # ── ROTATION SEARCH (every ROTATION_SEARCH_INTERVAL frames) ──────────────
    if ROTATION_SEARCH_ENABLED and frame_num % ROTATION_SEARCH_INTERVAL == 0:
        # Run 0°/90°/180°/270° search to find true heading
        # Update rotation_heading with best result
        pass  # implement using rotation_search.find_heading_by_rotation()

    # ── PREPROCESS LIVE FRAME ─────────────────────────────────────────────────
    proc, mask, diag = preprocess_live(frame, heading_deg=heading)
    curr_gray = cv2.cvtColor(proc, cv2.COLOR_BGR2GRAY)

    # ── EXTRACT LIVE KEYPOINTS ONCE (BUG-4 fix) ───────────────────────────────
    if USE_SUPERGLUE:
        live_sp = sp_matcher.extract(curr_gray)
    live_feat = fallback_matcher.extract(proc, mask)  # always extract for fallback

    # ── TILE SEARCH ───────────────────────────────────────────────────────────
    candidates = searcher.get_candidates()
    best_conf  = 0.0
    best_H     = None
    best_tx    = best_ty = None
    best_tile_img = None

    for tx, ty in candidates:
        tile_raw = reader.get_tile(tx, ty)
        if tile_raw is None: continue
        tile_proc = preprocess_tile(tile_raw)

        # ── MATCH ─────────────────────────────────────────────────────────────
        if USE_SUPERGLUE and live_sp is not None:
            tile_sp = sp_matcher.extract(cv2.cvtColor(tile_proc, cv2.COLOR_BGR2GRAY))
            if tile_sp is not None:
                match_dict = sg_matcher.match(live_sp, tile_sp)
                conf, H = sg_matcher.compute_homography(
                    match_dict,
                    live_sp['keypoints'], tile_sp['keypoints'])
        else:
            conf, H = fallback_matcher.match_live_to_tile(live_feat, tile_proc, tx, ty)

        if conf > best_conf:
            best_conf, best_H = conf, H
            best_tx, best_ty = tx, ty
            best_tile_img = tile_proc

    # ── DECISION ──────────────────────────────────────────────────────────────
    threshold = SUPERGLUE_CONFIDENCE if USE_SUPERGLUE else FALLBACK_CONFIDENCE
    inliers = 0
    status = "STATUS: SEARCHING"

    if best_conf >= threshold and best_H is not None:
        pos = extract_position(best_H, RESIZE_H, RESIZE_W,
                               best_tx, best_ty, last_lat, last_lon,
                               alt_m=last_alt)
        if pos is not None:
            prev_lat, prev_lon = last_lat, last_lon
            last_lat, last_lon = pos              # ← WRITE POINT 1 (confirmed match)
            heading = bearing_deg(prev_lat, prev_lon, last_lat, last_lon)
            searcher.on_match_success(best_tx, best_ty, last_lat, last_lon)
            lk.reinitialize(curr_gray, last_lat, last_lon, last_alt, scale_mpp)
            lk_frames = 0
            status = "TERRAIN MATCH LOCK: ACTIVE"
            inliers = max(MIN_INLIERS, int(best_conf * 20))
        else:
            if best_tx: searcher.on_weak_match(best_tx, best_ty)
            searcher.on_match_failure()
            status = "TERRAIN MATCH: ACQUIRING SEARCH..."
    else:
        if best_tx: searcher.on_weak_match(best_tx, best_ty)
        searcher.on_match_failure()
        # LK fallback
        if prev_gray is not None and lk_frames < LK_MAX_CONSECUTIVE:
            lk_lat, lk_lon, lk_conf, reliable = lk.track(
                prev_gray, curr_gray, last_alt, CAMERA_FOV_DEG, scale_mpp)
            if reliable:
                last_lat, last_lon = lk_lat, lk_lon  # ← WRITE POINT 2 (reliable LK)
                lk_frames += 1
                status = "TERRAIN LOCK LOSS: ACTIVE (LK FALLBACK)"
            else:
                status = "TERRAIN LOCK LOSS: UNRELIABLE"
        else:
            status = "STATUS: SEARCHING"

    # ── TELEMETRY ─────────────────────────────────────────────────────────────
    gpgga = build_gpgga(last_lat, last_lon, last_alt)
    gprmc = build_gprmc(last_lat, last_lon, 0.0, heading)
    packet = encode_packet(last_lat, last_lon, last_alt, heading,
                           0.0, best_conf, 0)
    tx_count += 1

    # ── HUD + LOG ─────────────────────────────────────────────────────────────
    latency_ms = (time.perf_counter() - t0) * 1000
    hud_frame = hud.render(proc, best_tile_img, mask, status,
                            last_lat, last_lon, last_alt, heading,
                            inliers, best_conf, frame_num, tx_count,
                            searcher.current_radius, latency_ms,
                            packet, engine_name, diag)
    logger.log(frame_num, last_lat, last_lon, last_alt, heading,
               best_conf, inliers, status, latency_ms)

    if SHOW_DISPLAY:
        cv2.imshow("VGPS", hud_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): break
    if out_writer: out_writer.write(hud_frame)

    prev_gray = curr_gray.copy()
```

SHUTDOWN: release cap, close reader, close logger, destroy windows.
Print summary: total frames, match rate %, average confidence, average latency.

---

## PHASE 7 — UTILITIES + TOOLS

### `utils/geo_math.py`
`haversine_m`, `bearing_deg`, `speed_knots`, `decimal_to_nmea`, `metres_per_pixel_from_alt`.

### `utils/logger.py`
CSV: frame, timestamp_ms, lat, lon, alt, heading, confidence, inliers, status, latency_ms, radius, engine.
Flush every 10 rows. Include `get_summary()` for end-of-run stats.

### `tools/build_osm_semantic.py`
Offline tool to rasterise OSM PBF/XML vector data into semantic colour .mbtiles.
Buildings=RED, Roads=GREY, Farmland=GREEN, Water=BLUE, Other=WHITE.
Uses `osmium` or `pyosmium` for parsing, Pillow/OpenCV for rasterisation.

### `requirements.txt`
```
opencv-python>=4.8.0
numpy>=1.24.0
pyserial>=3.5
torch>=2.0.0          # for SuperPoint/SuperGlue and Depth Anything V2
torchvision>=0.15.0
onnxruntime>=1.16.0   # alternative inference for edge devices
tqdm>=4.65.0
```

### `setup.sh`
```bash
#!/bin/bash
# Install dependencies on Ubuntu 22.04 / Raspberry Pi / Jetson
sudo apt update && sudo apt install -y python3-pip libopencv-dev
pip3 install -r requirements.txt
# Download SuperPoint + SuperGlue weights
mkdir -p weights
echo "Download weights from:"
echo "  SuperPoint: https://github.com/magicleap/SuperPointPretrainedNetwork"
echo "  SuperGlue:  https://github.com/magicleap/SuperGluePretrainedNetwork"
echo "  Depth Anything V2 Small: https://huggingface.co/depth-anything/Depth-Anything-V2-Small"
echo "Place .pth files in ./weights/"
```

---

## VERIFICATION CHECKLIST — DO THIS BEFORE FINISHING

Search through every generated file and confirm:

```
CHECK 1: TMS Y-FLIP
  Find: "slippy_to_tms_y" or "(2**zoom - 1) - ty"
  Must appear in: mbtiles_reader.py
  Must NOT appear anywhere else (tile_math.py handles slippy, reader handles TMS)

CHECK 2: BUG-1 RADIUS EXPANSION
  In tile_searcher.py → on_match_failure():
    Assert: self._radius increases (or is capped at max)
  In tile_searcher.py → get_candidates():
    Assert: uses self._radius (not a hardcoded value)
  Log line present: "[SEARCH] r={} center=({},{}) candidates={}"

CHECK 3: BUG-3 POSITION SAFETY
  In main.py: grep for "last_lat =" and "last_lon ="
  Count the assignment lines.
  Must be EXACTLY 2 locations:
    (a) after "if pos is not None:" (confirmed match)
    (b) after "if reliable:" (reliable LK track)
  Zero assignments in any failure/fallback branch.

CHECK 4: BUG-4 LATENCY
  In main.py: live keypoint extraction happens BEFORE the "for tx, ty in candidates" loop.
  Inside the loop: only TILE extraction or cache lookup (no live extraction).

CHECK 5: STARTUP SAFETY
  In mbtiles_reader.py → startup_check():
    If initial tile not in DB → raises RuntimeError with instructions.
    Saves debug_tile_TMS.jpg for visual verification.
```

---

## RUN ORDER

```bash
# Step 1: Verify your database covers the flight area
python tools/inspect_mbtiles.py --mbtiles map.mbtiles --zoom 18 \
    --lat 23.7304 --lon 120.3706
# Open debug_initial_tile.jpg and verify it shows Taiwan farmland/roads

# Step 2: Verify tile math
python tools/verify_tile_math.py

# Step 3: Run the system
python main.py --video down1.mp4 --mbtiles map.mbtiles

# If no SuperGlue weights: AKAZE+ORB fallback activates automatically
# Check console for: "[STARTUP] Engine: AKAZE+ORB (fallback)"
```

---

## BEGIN

Start with **Phase 1**: create `config.py`, `tools/inspect_mbtiles.py`,
`tools/verify_tile_math.py`.

After creating each file:
1. Run `python -m py_compile <filename>` and show the output.
2. List what was created.
3. Ask: "Phase 1 complete. Ready for Phase 2?"

Do NOT proceed to the next phase without confirmation.
Do NOT write placeholder `# TODO` comments — implement every function completely.

