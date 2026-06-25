"""
main.py — MOONFLYER 2026 Unified Pipeline Entry Point.

Replaces: old main.py + tests/simulate_flight.py
Delete:   tests/simulate_flight.py (all functionality absorbed here)

Two modes, one codebase:
  VIDEO:  python main.py --source flight.mp4 --srt flight.srt --db data/chiayi.mbtiles --display
  LIVE:   python main.py --source 0 --db data/chiayi.mbtiles --serial /dev/ttyUSB0

Structure: Phase 1 (INPUT) → Phase 2 (PROCESS) → Phase 3 (OUTPUT)
"""

import argparse
import csv
import json
import logging
import math
import multiprocessing
import os
import queue
import signal
import socket
import sys
import threading
import time
from datetime import datetime
from typing import Optional, Tuple

import cv2
import numpy as np

# ── CUDAGraph dynamic shape freeze override ──────────────────────────────────
try:
    import torch._inductor.config
    torch._inductor.config.triton.cudagraph_skip_dynamic_graphs = True
except (ImportError, AttributeError):
    pass

# ── Project modules ──────────────────────────────────────────────────────────
from config import (
    CONFIG, validate_config, BoundingBox, MIN_MATCH_ALT_M,
    MIN_RECOVERY_MATCH_ALT_M, RECOVERY_MATCH_LOST_FRAMES,
    MAP_LOCK_HOLD_FRAMES,
)
from map_database.mbtiles_store import MBTilesStore
from map_database.tile_math import lat_lon_to_tile, haversine_distance_m
from nmea_output.nmea_builder import build_position_sentences
from nmea_output.serial_injector import SerialInjector
from vision_pipeline.srt_parser import SRTTelemetrySource
from tests.video_streamer import AsyncVideoStreamer, SequentialVideoReader
from utils.health_monitor import HealthMonitor
from utils.logger import setup_logging
from utils.kalman_filter import PositionKalmanFilter
from vision_pipeline.camera_model import UAVCameraModel, AttitudeStamp
from vision_pipeline.multi_db_search import MultiDatabaseSearch, load_databases
from vision_pipeline.visual_odometry import VisualOdometry
from vision_pipeline.depth_estimator import DepthEstimator
from vision_pipeline.homography import HomographyDecomposer
from vision_pipeline.pipeline import (
    SharedCorrectionBuffer, ReAnchoredOdometry,
    matcher_process_worker, SHARED_BUFFER_SIZE,
)
from tools.live_map import generate_postflight_map
from tools.benchmark_report import (
    RunSummary,
    summary_from_errors,
    generate_benchmark_report,
    append_summary_row,
)
import config as app_config

logger = logging.getLogger(__name__)

# Navigation states
NAV_BOOT = 0
NAV_LOCK = 1
NAV_DR   = 2

NAV_STATE_LABELS = {
    NAV_BOOT: "NAV: BOOT",
    NAV_LOCK: "NAV: MAP_LOCK",
    NAV_DR: "NAV: DR",
}


def _nav_state_label(state: int, alt_m: float, match_alt_min: float) -> str:
    """Human-readable nav state including altitude gate annotation."""
    base = NAV_STATE_LABELS.get(state, "NAV: ?")
    if alt_m < match_alt_min and state not in (NAV_BOOT, NAV_LOCK):
        return f"{base} | ALT_GATE: matching suspended"
    return base


def _apply_hardware_attitude(
    telem,
    camera_model,
    vo,
    *,
    current_heading: float,
    current_alt: float,
) -> tuple[float, float, float, float]:
    """
    Apply SRT/hardware attitude to all navigation subsystems.

    When telemetry is present, heading (yaw), pitch, roll, and altitude from
    SRT take priority over homography-derived values.

    Returns:
        (heading_deg, pitch_deg, roll_deg, altitude_m)
    """
    pitch_deg = telem.pitch if telem is not None and telem.pitch is not None else 0.0
    roll_deg = telem.roll if telem is not None and telem.roll is not None else 0.0
    heading_deg = current_heading
    altitude_m = current_alt

    if telem is not None:
        if telem.heading is not None:
            heading_deg = telem.heading
        if telem.rel_alt is not None:
            altitude_m = telem.rel_alt
        elif telem.alt_m is not None:
            altitude_m = telem.alt_m

    vo.update_attitude(pitch_deg=pitch_deg, roll_deg=roll_deg)

    camera_model.vision_pose.heading_deg = heading_deg
    camera_model.vision_pose.altitude_m = altitude_m
    camera_model.vision_pose.pitch_rad = math.radians(pitch_deg)
    camera_model.vision_pose.roll_rad = math.radians(roll_deg)

    return heading_deg, pitch_deg, roll_deg, altitude_m


def _should_accept_correction(
    corr_lat: float,
    corr_lon: float,
    corr_conf: float,
    est_lat: Optional[float],
    est_lon: Optional[float],
    lost_frames: int,
    current_alt: float,
    match_alt_min: float,
    has_cruised_alt: bool,
    corr_inliers: int = 0,
) -> tuple[bool, str]:
    """
    Accept map corrections using vision quality + consistency with the current
    estimate only. SRT/GPS position is never used here (competition GNSS-denied).
    """
    if not has_cruised_alt and current_alt < match_alt_min:
        return False, "climb phase — matching disabled below cruise altitude"

    if corr_conf < 0.35 or corr_inliers < 12:
        return False, f"below map-lock quality (conf={corr_conf:.2f}, inliers={corr_inliers})"

    if est_lat is not None and est_lon is not None:
        snap_dist = haversine_distance_m(est_lat, est_lon, corr_lat, corr_lon)
        if lost_frames > 200:
            max_snap = 120.0
        elif lost_frames > RECOVERY_MATCH_LOST_FRAMES:
            max_snap = 80.0
        else:
            max_snap = 50.0
        if corr_conf >= 0.70 and corr_inliers >= 16:
            max_snap = max(max_snap, 100.0)
        if corr_conf >= 0.85 and corr_inliers >= 22:
            max_snap = max(max_snap, 150.0)
        if snap_dist > max_snap and corr_conf < 0.80:
            return False, (
                f"correction snap {snap_dist:.0f}m from estimate "
                f"(max {max_snap:.0f}m)"
            )

    return True, ""


class UdpTelemetryBroadcaster:
    """
    Non-blocking JSON telemetry broadcast over UDP (connectionless datagram).

    Uses a thread-safe queue(maxsize=1) — drops stale frames if the sender
    thread falls behind; never blocks the main navigation loop.
    """

    def __init__(self, ip: str = "127.0.0.1", port: int = 13131) -> None:
        self._addr = (ip, port)
        self._queue: queue.Queue = queue.Queue(maxsize=1)
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._sock: Optional[socket.socket] = None

    def start(self) -> None:
        self._running = True
        self._thread = threading.Thread(
            target=self._run, name="UdpTelemetry", daemon=True
        )
        self._thread.start()
        logger.info("UDP telemetry broadcaster started → %s:%d", self._addr[0], self._addr[1])

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None

    def send(self, payload: dict) -> None:
        try:
            self._queue.put_nowait(payload)
        except queue.Full:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait(payload)
            except queue.Full:
                pass

    def _ensure_socket(self) -> None:
        if self._sock is not None:
            return
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        self._sock.setblocking(True)

    def _run(self) -> None:
        while self._running:
            try:
                payload = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                self._ensure_socket()
                data = json.dumps(payload, separators=(",", ":")).encode("utf-8")
                self._sock.sendto(data, self._addr)
            except OSError as exc:
                logger.warning("UDP telemetry send failed: %s — recreating socket", exc)
                if self._sock is not None:
                    try:
                        self._sock.close()
                    except OSError:
                        pass
                    self._sock = None

# ─────────────────────────────────────────────────────────────────────────────
# Graceful shutdown
# ─────────────────────────────────────────────────────────────────────────────
_SHUTDOWN = False

def _handle_signal(signum, frame) -> None:
    global _SHUTDOWN
    logger.info("Shutdown signal received.")
    _SHUTDOWN = True

signal.signal(signal.SIGINT, _handle_signal)
signal.signal(signal.SIGTERM, _handle_signal)


# ═════════════════════════════════════════════════════════════════════════════
# PHASE 1 — INPUT
# ═════════════════════════════════════════════════════════════════════════════

def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    p = argparse.ArgumentParser(
        description="MOONFLYER 2026 — Unified GNSS-Denied Navigation Pipeline")
    p.add_argument("--source", required=True,
                   help="Camera index (0,1,2..) or video file path (*.mp4)")
    p.add_argument("--srt", default=None,
                   help="Pixhawk telemetry (.srt in video mode): seed GPS, heading, altitude")
    p.add_argument("--db", required=True,
                   help="Path to .mbtiles database file")
    p.add_argument("--out", default=None,
                   help="Output CSV log path (default: logs/flight_<timestamp>.csv)")
    p.add_argument("--display", action="store_true",
                   help="Show live cv2 overlay window")
    p.add_argument("--serial", default=None,
                   help="Serial port for NMEA output (e.g. /dev/ttyUSB0)")
    p.add_argument("--seed-lat", type=float, default=None,
                   help="Override Pixhawk/SRT takeoff latitude (default: first SRT block)")
    p.add_argument("--seed-lon", type=float, default=None,
                   help="Override Pixhawk/SRT takeoff longitude (default: first SRT block)")
    p.add_argument("--debug", action="store_true",
                   help="Enable DEBUG logging")
    p.add_argument("--limit", type=int, default=None,
                   help="Limit number of frames to process in video mode")
    p.add_argument("--export-html", action="store_true",
                   help="Generate interactive HTML map from CSV results at the end of the run")
    p.add_argument("--match-alt-min", type=float, default=MIN_MATCH_ALT_M,
                   help="Minimum relative altitude (AGL) in meters for enabling map matching (default: 20.0)")
    p.add_argument("--srt-offset-ms", type=int, default=0,
                   help="Shift SRT telemetry lookup by N ms (positive = SRT ahead of video)")
    p.add_argument("--waypoints", default=None,
                   help="Path to Mission Planner waypoint file (.txt) for HTML overlay")
    p.add_argument("--udp-ip", default="127.0.0.1",
                   help="UDP destination IP for JSON telemetry broadcast (default: 127.0.0.1)")
    p.add_argument("--udp-port", type=int, default=13131,
                   help="UDP destination port for JSON telemetry broadcast (default: 13131)")
    p.add_argument("--no-udp", action="store_true",
                   help="Disable UDP telemetry broadcast")
    p.add_argument("--fov", type=float, default=None,
                   help="Horizontal camera FOV in degrees (default: PW313 65°)")
    p.add_argument("--sweep-fov", default=None, metavar="START:END:STEP",
                   help="Sweep FOV range, e.g. 55:75:5")
    p.add_argument("--benchmark", action="store_true",
                   help="Run FOV × (VO/TM) benchmark matrix; writes comparison HTML")
    p.add_argument("--benchmark-html", default=None,
                   help="Output path for benchmark comparison HTML")
    p.add_argument("-dtm", "--disable-terrain-matching", action="store_true",
                   dest="disable_terrain_matching",
                   help="Disable terrain matching (VO / optical flow only)")
    return p.parse_args()


def get_bbox_from_mbtiles(db_path: str) -> Optional[BoundingBox]:
    """Alias for mbtiles metadata bounds lookup."""
    return _flight_bbox_from_db(db_path)


def _parse_fov_sweep(spec: str) -> list[float]:
    parts = spec.split(":")
    if len(parts) != 3:
        raise ValueError("--sweep-fov must be START:END:STEP (e.g. 55:75:5)")
    start, end, step = (float(p) for p in parts)
    if step <= 0:
        raise ValueError("--sweep-fov step must be positive")
    if end < start:
        raise ValueError("--sweep-fov END must be >= START")
    fovs: list[float] = []
    f = start
    while f <= end + 1e-6:
        fovs.append(round(f, 4))
        f += step
    if not fovs:
        raise ValueError("--sweep-fov produced no FOV values")
    return fovs


def _apply_sweep_fov_args(args: argparse.Namespace) -> None:
    if args.sweep_fov and args.fov is not None:
        raise ValueError("Use only one of --fov or --sweep-fov")
    if args.sweep_fov:
        _parse_fov_sweep(args.sweep_fov)


def _resolve_fovs_to_run(args: argparse.Namespace) -> list[float]:
    if args.sweep_fov:
        return _parse_fov_sweep(args.sweep_fov)
    if args.fov is not None:
        return [args.fov]
    return [app_config.DEFAULT_CAMERA_FOV_DEG]


def _resolve_out_path(
    args: argparse.Namespace,
    fov_deg: float,
    *,
    benchmark_ts: Optional[str] = None,
    mode: Optional[str] = None,
    session_ts: Optional[str] = None,
    disable_terrain_matching: bool = False,
) -> str:
    """Resolve CSV path. FOV runs use logs/benchmark_<ts>_fov<N>_vo.csv."""
    if args.out and benchmark_ts is None and session_ts is None:
        return args.out
    os.makedirs("logs", exist_ok=True)
    ts = benchmark_ts or session_ts or datetime.now().strftime("%Y%m%d_%H%M%S")
    fov_i = int(round(fov_deg))
    if mode is None:
        mode = "vo" if disable_terrain_matching else "tm"
    use_benchmark_name = (
        benchmark_ts is not None
        or args.fov is not None
        or args.sweep_fov is not None
        or args.benchmark
    )
    if use_benchmark_name:
        return f"logs/benchmark_{ts}_fov{fov_i}_{mode}.csv"
    return f"logs/flight_{ts}.csv"


def _log_fov_sweep_winner(results: list[RunSummary]) -> None:
    vo_results = [r for r in results if not r.terrain_matching]
    if len(vo_results) < 2 or len({r.fov_deg for r in vo_results}) < 2:
        return
    ranked = sorted(vo_results, key=lambda r: r.mean_err_m)
    logger.info("FOV SWEEP RESULTS (VO only, lower mean ERR is better)")
    for i, r in enumerate(ranked, 1):
        marker = " ← BEST" if i == 1 else ""
        logger.info(
            "  #%d  FOV %.0f°  mean=%.2f m  max=%.2f m  RMSE=%.2f m  within 50m=%.1f%%%s",
            i, r.fov_deg, r.mean_err_m, r.max_err_m, r.rmse_m, r.pct_within_50m, marker,
        )
    best = ranked[0]
    logger.info(
        "Recommended horizontal FOV: %.0f° (mean err %.2f m)",
        best.fov_deg, best.mean_err_m,
    )


def _detect_source_type(source: str) -> str:
    """Detect whether source is a camera index or video file."""
    if source.isdigit():
        return "camera"
    if os.path.isfile(source):
        return "video"
    raise FileNotFoundError(f"Source '{source}' is not a valid camera index or file path.")


def _flight_bbox_from_db(db_path: str) -> Optional[BoundingBox]:
    """Read coverage bounds from mbtiles metadata (competition-safe, not from SRT)."""
    import sqlite3
    try:
        conn = sqlite3.connect(db_path)
        row = conn.execute(
            "SELECT value FROM metadata WHERE name='bounds' LIMIT 1"
        ).fetchone()
        conn.close()
        if row and row[0]:
            west, south, east, north = (float(v) for v in row[0].split(","))
            return BoundingBox(north=north, south=south, east=east, west=west)
    except (OSError, ValueError, sqlite3.Error) as exc:
        logger.warning("Could not read mbtiles bounds from %s: %s", db_path, exc)
    return None


def _load_database(db_path: str):
    """Load .mbtiles database."""
    if not os.path.isfile(db_path):
        logger.error("Database not found: %s", db_path)
        sys.exit(1)
    databases = load_databases([db_path])
    if not databases:
        logger.error("Failed to load database: %s", db_path)
        sys.exit(1)
    return databases


def _resolve_seed(args, telem_src: Optional[SRTTelemetrySource]) -> Tuple[float, float]:
    """
    Initial position seed — last Pixhawk GPS fix before GNSS jamming.

    Priority: --seed-lat/lon override → first SRT block → config bbox centre.
    SRT/Pixhawk lat/lon is used only for this one-time seed, not ongoing navigation.
    """
    if args.seed_lat is not None and args.seed_lon is not None:
        logger.info(
            "Takeoff seed: lat=%.6f, lon=%.6f (CLI override)",
            args.seed_lat, args.seed_lon,
        )
        return args.seed_lat, args.seed_lon

    if telem_src is not None:
        fix = telem_src.get_takeoff_fix()
        if fix is not None and fix.lat is not None and fix.lon is not None:
            logger.info(
                "Takeoff seed: lat=%.6f, lon=%.6f (Pixhawk/SRT last GPS fix before jamming)",
                fix.lat, fix.lon,
            )
            return fix.lat, fix.lon

    bbox = CONFIG.flight_test_bbox
    seed_lat = (bbox.north + bbox.south) / 2.0
    seed_lon = (bbox.east + bbox.west) / 2.0
    logger.info(
        "Takeoff seed: lat=%.6f, lon=%.6f (config bbox — pass --srt or --seed-lat/lon)",
        seed_lat, seed_lon,
    )
    return seed_lat, seed_lon


def _initial_attitude_from_pixhawk(
    telem_src: Optional[SRTTelemetrySource],
) -> Tuple[float, float]:
    """Initial heading (deg) and altitude (m) from Pixhawk/SRT takeoff block."""
    if telem_src is None:
        return 0.0, 50.0
    fix = telem_src.get_takeoff_fix()
    if fix is None:
        return 0.0, 50.0
    heading = fix.heading if fix.heading is not None else 0.0
    if fix.rel_alt is not None:
        alt = fix.rel_alt
    elif fix.alt_m is not None:
        alt = fix.alt_m
    else:
        alt = 50.0
    return heading, alt


# ═════════════════════════════════════════════════════════════════════════════
# PHASE 2 — PROCESS (main loop + background matcher)
# ═════════════════════════════════════════════════════════════════════════════

def _init_csv_writer(csv_path: str):
    """Open CSV file and return (file_handle, writer)."""
    os.makedirs(os.path.dirname(os.path.abspath(csv_path)) or ".", exist_ok=True)
    fh = open(csv_path, "w", newline="")
    fieldnames = [
        "frame_index", "timestamp_ms",
        "gt_lat", "gt_lon", "gt_alt", "gt_heading",
        "est_lat", "est_lon",
        "error_m", "heading_source",
        "nav_state", "map_confidence", "map_inliers",
    ]
    writer = csv.DictWriter(fh, fieldnames=fieldnames)
    writer.writeheader()
    return fh, writer


def run_pipeline(
    args: argparse.Namespace,
    *,
    fov_deg: Optional[float] = None,
    disable_terrain_matching: bool = False,
    csv_path_override: Optional[str] = None,
    session_ts: Optional[str] = None,
) -> Optional[RunSummary]:
    """Execute the unified navigation pipeline."""
    cfg = CONFIG
    active_fov = fov_deg if fov_deg is not None else cfg.camera_fov_deg
    app_config.current_fov = active_fov
    cfg.camera_fov_deg = active_fov
    fov_tag = f"[{active_fov:g}° FOV] "

    # ── Phase 1: Initialize all I/O sources ──────────────────────────────
    source_type = _detect_source_type(args.source)
    is_video = (source_type == "video")

    # Warn if --srt provided for camera mode
    if not is_video and args.srt:
        logger.warning("--srt ignored in camera mode.")

    # Video: sequential reader (one thread owns VideoCapture — no double-read race).
    # Live camera: async streamer with realtime frame dropping.
    src_arg = int(args.source) if args.source.isdigit() else args.source
    if is_video:
        frame_src = SequentialVideoReader(source=src_arg, srt_path=args.srt)
    else:
        frame_src = AsyncVideoStreamer(source=src_arg, realtime=True, srt_path=args.srt)
    if not frame_src.start():
        logger.error("Failed to start video streamer.")
        sys.exit(1)

    focal_px = app_config.horizontal_focal_length_px(frame_src.width)
    tm_label = "OFF (-dtm)" if disable_terrain_matching else "ON"
    logger.info("%s--- Starting Pipeline Run ---", fov_tag)
    logger.info(
        "%sResolution: %dx%d | focal: %.1f px | TM: %s",
        fov_tag, frame_src.width, frame_src.height, focal_px, tm_label,
    )
    if disable_terrain_matching:
        logger.warning(
            "%sTerrain matching DISABLED — optical flow / dead reckoning only.",
            fov_tag,
        )

    # TelemetrySource
    telem_src = None
    if is_video and args.srt:
        telem_src = SRTTelemetrySource(args.srt)

    # Database
    databases = _load_database(args.db)

    # Takeoff fix: last Pixhawk GPS + initial heading/alt (SRT in video mode)
    seed_lat, seed_lon = _resolve_seed(args, telem_src)
    pixhawk_heading, pixhawk_alt = _initial_attitude_from_pixhawk(telem_src)
    if telem_src is not None:
        fix = telem_src.get_takeoff_fix()
        if fix is not None:
            logger.info(
                "Pixhawk/SRT takeoff attitude: heading=%.1f° alt=%.1fm",
                pixhawk_heading,
                pixhawk_alt,
            )

    # CSV output
    csv_path = csv_path_override or _resolve_out_path(
        args,
        active_fov,
        session_ts=session_ts,
        disable_terrain_matching=disable_terrain_matching,
    )
    csv_fh, csv_writer = _init_csv_writer(csv_path)

    # NMEA injector
    injector = None
    if args.serial:
        injector = SerialInjector(port=args.serial, baud=115200)
        injector.start()

    # UDP telemetry (always on unless --no-udp)
    udp_broadcaster = None
    if not args.no_udp:
        udp_broadcaster = UdpTelemetryBroadcaster(ip=args.udp_ip, port=args.udp_port)
        udp_broadcaster.start()

    # Vision pipeline components (FOV comes from app_config.current_fov set above)
    camera_model = UAVCameraModel(
        image_w=frame_src.width, image_h=frame_src.height)
    camera_model.refresh_intrinsics()
    vo = VisualOdometry(camera_fov_deg=active_fov)
    vo.reset_position(seed_lat, seed_lon)
    depth_est = DepthEstimator(use_fp16=True)
    depth_est.load()
    health = HealthMonitor(window=100)

    # Kalman filter
    kf = PositionKalmanFilter(init_lat=seed_lat, init_lon=seed_lon,
                               dt=1.0 / frame_src.fps)

    # Multiprocessing
    matcher_queue = multiprocessing.Queue(maxsize=2)
    shared_array = multiprocessing.Array('d', [0.0] * SHARED_BUFFER_SIZE)
    lock = multiprocessing.Lock()
    shared_buffer = SharedCorrectionBuffer(shared_array, lock)
    re_anchored = ReAnchoredOdometry()
    re_anchored.reset(seed_lat, seed_lon)

    # Flight area constraint — mbtiles coverage or config bbox (never SRT waypoints)
    db_bbox = _flight_bbox_from_db(args.db)
    flight_bbox = db_bbox or cfg.flight_test_bbox
    if flight_bbox.contains(seed_lat, seed_lon):
        logger.info("flight_bbox VALIDATED: covers seed (%.6f, %.6f)", seed_lat, seed_lon)
    logger.info(
        "%sActive Bounds -> N:%.4f, S:%.4f, E:%.4f, W:%.4f",
        fov_tag, flight_bbox.north, flight_bbox.south, flight_bbox.east, flight_bbox.west,
    )
    if disable_terrain_matching:
        logger.info("Map matching disabled (-dtm)")
    else:
        logger.info("Map matching enabled for frames with rel_alt >= %.1f m", args.match_alt_min)

    # Background matcher process (skipped in -dtm / VO-only mode)
    matcher_proc = None
    if not disable_terrain_matching:
        matcher_proc = multiprocessing.Process(
            target=matcher_process_worker,
            args=(matcher_queue, shared_array, lock, [args.db],
                  cfg.zoom_level, cfg.confidence_threshold,
                  seed_lat, seed_lon, active_fov,
                  frame_src.width, frame_src.height,
                  False, flight_bbox,
                  args.match_alt_min),
            daemon=True)
        matcher_proc.start()
        if is_video:
            logger.info(
                "%sVideo mode: warming up background matcher (6s) for SuperPoint load...",
                fov_tag,
            )
            time.sleep(6.0)

    # State
    prev_telem_ms: Optional[float] = None
    current_heading = pixhawk_heading
    current_alt = pixhawk_alt
    nav_state = NAV_BOOT
    prev_vo_res: Optional[Tuple[float, float]] = None
    last_correction_time = -1.0
    frame_count = 0
    nmea_counter = 0
    errors_for_summary: list = []
    lost_frames: int = 0  # FIX 2: frames since last MAP_LOCK correction
    last_lock_lat: Optional[float] = None
    last_lock_lon: Optional[float] = None
    has_cruised_alt: bool = False
    main_confirmed_lock: bool = False

    # Task 1: tracking state — ARMED when rel_alt > 0.5 m (SRT or live telemetry)
    is_armed = False
    prev_rel_alt: Optional[float] = None
    prev_gt_heading: Optional[float] = None
    map_matching_enabled = False
    srt_hardware_ts_ms: int = 0

    logger.info("=" * 60)
    logger.info("MOONFLYER 2026 — Unified Pipeline Started")
    logger.info(
        "Source: %s | DB: %s | Mode: %s | FOV: %.1f°",
        args.source, args.db, source_type, active_fov,
    )
    logger.info(
        "Pixhawk model: takeoff GPS from SRT seed; heading/alt/speed each frame; "
        "position after jamming = VO + map lock only"
    )
    logger.info("=" * 60)

    # ── Phase 2: Main processing loop ────────────────────────────────────
    try:
        while not _SHUTDOWN:
            t_loop = time.monotonic()

            # 1. Read frame
            ok, frame, ts_ms = frame_src.read_with_timestamp()
            if not ok:
                if is_video:
                    logger.info("Video ended at frame %d.", frame_count)
                    break
                time.sleep(0.01)
                continue

            frame_count += 1
            if args.limit is not None and frame_count > args.limit:
                logger.info("Reached frame limit of %d. Stopping.", args.limit)
                break
            timestamp_us = ts_ms * 1000
            telem_lookup_ms = float(ts_ms) + float(args.srt_offset_ms)

            # Single grayscale conversion for fast + slow loops
            if len(frame.shape) == 3:
                gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            else:
                gray_frame = frame

            # 2. Get telemetry
            telem = telem_src.get(telem_lookup_ms) if telem_src is not None else None
            heading_source = "VISUAL"
            gt_lat = gt_lon = gt_alt = gt_heading = None
            pitch_deg = roll_deg = 0.0

            # Calculate exact time delta (dt) from SRT hardware timestamps
            dt = 1.0 / frame_src.fps  # default fallback
            if telem is not None:
                srt_hardware_ts_ms = int(telem.start_ms)
                if prev_telem_ms is not None:
                    dt_parsed = (telem.timestamp_ms - prev_telem_ms) / 1000.0
                    if 0.0 < dt_parsed < 2.0:
                        dt = dt_parsed
                prev_telem_ms = telem.timestamp_ms

                gt_lat, gt_lon = telem.lat, telem.lon
                gt_alt = telem.rel_alt if telem.rel_alt is not None else telem.alt_m
                gt_heading = telem.heading
                current_alt = gt_alt if gt_alt is not None else current_alt
                if telem.heading is not None:
                    current_heading = telem.heading
                    heading_source = telem.source
                else:
                    heading_source = "VISUAL"

                # ARMED: rel_alt > 0.5 m (inferred takeoff) or live-camera transition
                rel_for_arm = telem.rel_alt if telem.rel_alt is not None else telem.alt_m
                if not is_armed and rel_for_arm is not None and rel_for_arm > 0.5:
                    is_armed = True
                    nav_state = NAV_DR
                    map_matching_enabled = True
                    logger.info(
                        "ARMED inferred (rel_alt=%.1fm) — VO active, map match gated at %.0fm",
                        rel_for_arm, args.match_alt_min,
                    )
                if not is_video and not is_armed and telem_src is not None:
                    if telem_src.detect_armed_transition(
                        prev_rel_alt,
                        rel_for_arm,
                        prev_gt_heading,
                        telem.heading,
                        is_first_sample=(prev_rel_alt is None),
                    ):
                        is_armed = True
                        nav_state = NAV_DR
                        logger.info(
                            "ARMED detected (rel_alt=%.1fm hdg=%s) — nav_state BOOT → DR",
                            rel_for_arm if rel_for_arm is not None else -1,
                            f"{telem.heading:.1f}" if telem.heading is not None else "None",
                        )
                if rel_for_arm is not None:
                    prev_rel_alt = rel_for_arm
                if telem.heading is not None:
                    prev_gt_heading = telem.heading

            # First crossing of match altitude gate
            if not map_matching_enabled and current_alt >= args.match_alt_min:
                map_matching_enabled = True
                logger.info(
                    "Altitude gate cleared (%.1fm >= %.1fm). Map matching enabled.",
                    current_alt, args.match_alt_min,
                )
            if current_alt >= args.match_alt_min:
                has_cruised_alt = True

            if not is_armed:
                continue

            ground_speed_ms = telem.ground_speed_ms if telem is not None else None
            air_speed_ms = telem.air_speed_ms if telem is not None else None

            # SRT/hardware attitude: heading (yaw), pitch, roll, altitude
            current_heading, pitch_deg, roll_deg, current_alt = _apply_hardware_attitude(
                telem, camera_model, vo,
                current_heading=current_heading,
                current_alt=current_alt,
            )

            # Camera model uses estimated position for projection; attitude from SRT
            dr_lat, dr_lon = re_anchored.position
            lat_for_cam = dr_lat if dr_lat is not None else seed_lat
            lon_for_cam = dr_lon if dr_lon is not None else seed_lon

            camera_model.update_pose(
                lat=lat_for_cam,
                lon=lon_for_cam,
                alt_m=current_alt,
                heading_deg=current_heading,
                tilt_deg=pitch_deg,
                roll_deg=roll_deg,
                timestamp_us=timestamp_us,
                image_w=frame.shape[1],
                image_h=frame.shape[0],
            )

            camera_model.telemetry_buffer.push(AttitudeStamp(
                timestamp_us=timestamp_us,
                roll_rad=math.radians(roll_deg),
                pitch_rad=math.radians(pitch_deg),
                yaw_rad=math.radians(current_heading),
                alt_m=current_alt,
            ))

            # 3. Depth estimation (every 5 frames)
            scale_mpp = None
            if frame_count % 5 == 0:
                scale_mpp = depth_est.estimate_scale(frame, alt_m=current_alt)

            # 4. Kalman predict
            kf.predict(dt=dt)

            # 5. Visual odometry (fast loop — grayscale LK, SRT heading)
            vo_res = vo.process_frame(
                gray_frame, altitude_m=current_alt, scale_mpp=scale_mpp,
                heading_deg=current_heading, camera_model=None,
                timestamp_us=timestamp_us,
                ground_speed_ms=ground_speed_ms,
                air_speed_ms=air_speed_ms,
                dt_s=dt)

            delta_lat = delta_lon = 0.0
            if vo_res is not None:
                vo_lat, vo_lon = vo_res
                if prev_vo_res is not None:
                    delta_lat = vo_lat - prev_vo_res[0]
                    delta_lon = vo_lon - prev_vo_res[1]
                    kf.update_velocity(delta_lat / dt, delta_lon / dt, var=1e-10)
                prev_vo_res = vo_res

            re_anchored.update_relative(timestamp_us, delta_lat, delta_lon)

            # 6. Push frame to background matcher (cruise alt only; recovery after cruise)
            recovery_match = (
                has_cruised_alt
                and lost_frames >= RECOVERY_MATCH_LOST_FRAMES
                and current_alt >= MIN_RECOVERY_MATCH_ALT_M
            )
            if (
                not disable_terrain_matching
                and map_matching_enabled
                and has_cruised_alt
                and (current_alt >= args.match_alt_min or recovery_match)
                and not matcher_queue.full()
            ):
                try:
                    dr_lat, dr_lon = re_anchored.position
                    matcher_queue.put_nowait((
                        timestamp_us, gray_frame, current_alt,
                        current_heading, dr_lat, dr_lon,
                        None, None,
                        lost_frames, last_lock_lat, last_lock_lon,
                        pitch_deg, roll_deg,
                        main_confirmed_lock))
                except queue.Full:
                    pass

            # 7. Read correction from background matcher
            (corr_lat, corr_lon, corr_conf, corr_ts, corr_hdg,
             corr_scale, corr_alt, corr_pitch, corr_roll,
             corr_inliers) = shared_buffer.read()

            est_lat = est_lon = None
            confidence = 0.0
            map_inliers = 0

            if corr_ts > 0.0 and corr_ts > last_correction_time:
                kf_lat, kf_lon = kf.position
                accept, reject_reason = _should_accept_correction(
                    corr_lat, corr_lon, corr_conf,
                    kf_lat, kf_lon,
                    lost_frames, current_alt, args.match_alt_min,
                    has_cruised_alt,
                    corr_inliers=corr_inliers,
                )
                if not accept:
                    logger.warning(
                        "REJECTED map correction: %s (conf=%.3f inliers=%d)",
                        reject_reason, corr_conf, corr_inliers,
                    )
                    lost_frames += 1
                    health.record_match_failure()
                    if nav_state == NAV_LOCK and lost_frames > MAP_LOCK_HOLD_FRAMES:
                        nav_state = NAV_DR
                else:
                    is_recovery = (
                        has_cruised_alt
                        and lost_frames > 90
                        and corr_conf >= 0.50
                        and corr_inliers >= 14
                    )

                    if is_recovery:
                        logger.warning(
                            "RECOVERY SNAP accepted: conf=%.3f inliers=%d "
                            "lost_frames=%d. Overriding Kalman gate.",
                            corr_conf, corr_inliers, lost_frames,
                        )
                        dr_sm_lat, dr_sm_lon = corr_lat, corr_lon
                        re_anchored.reset(corr_lat, corr_lon, int(corr_ts))
                    else:
                        dr_sm_lat, dr_sm_lon = re_anchored.apply_correction(
                            int(corr_ts), corr_lat, corr_lon,
                            current_timestamp_us=timestamp_us)

                    vo.reset_position(dr_sm_lat, dr_sm_lon)
                    prev_vo_res = (dr_sm_lat, dr_sm_lon)

                    kf.x[0] = dr_sm_lat
                    kf.x[1] = dr_sm_lon
                    if is_recovery:
                        kf.P *= 10.0
                        logger.info("KF P inflated 10x after recovery snap.")
                    kf.update_absolute(dr_sm_lat, dr_sm_lon, confidence=corr_conf)

                    lock_heading = corr_hdg
                    lock_alt = corr_alt if corr_alt > 0.0 else current_alt
                    lock_pitch_rad = corr_pitch
                    lock_roll_rad = corr_roll
                    if telem is None:
                        current_heading = lock_heading
                        if lock_alt > 0.0:
                            current_alt = lock_alt
                    else:
                        current_heading, pitch_deg, roll_deg, current_alt = (
                            _apply_hardware_attitude(
                                telem, camera_model, vo,
                                current_heading=current_heading,
                                current_alt=current_alt,
                            )
                        )
                        lock_heading = current_heading
                        lock_alt = current_alt
                        lock_pitch_rad = math.radians(pitch_deg)
                        lock_roll_rad = math.radians(roll_deg)

                    vo.reset_from_map_lock(
                        lat=dr_sm_lat, lon=dr_sm_lon,
                        heading_deg=lock_heading, altitude_m=lock_alt)
                    camera_model.vision_pose.update_from_decomposition({
                        "lat": corr_lat, "lon": corr_lon,
                        "alt": lock_alt, "heading": lock_heading,
                        "pitch": lock_pitch_rad, "roll": lock_roll_rad,
                        "confidence": corr_conf, "inliers": corr_inliers,
                        "timestamp_us": int(corr_ts)})
                    camera_model.update_pose(
                        lat=dr_sm_lat, lon=dr_sm_lon,
                        alt_m=lock_alt,
                        heading_deg=lock_heading,
                        tilt_deg=math.degrees(lock_pitch_rad),
                        roll_deg=math.degrees(lock_roll_rad),
                        timestamp_us=timestamp_us,
                        image_w=frame.shape[1],
                        image_h=frame.shape[0],
                    )
                    last_correction_time = corr_ts
                    nav_state = NAV_LOCK
                    lost_frames = 0
                    if corr_conf >= 0.35 and corr_inliers >= 12:
                        main_confirmed_lock = True
                    last_lock_lat, last_lock_lon = dr_sm_lat, dr_sm_lon
                    confidence = corr_conf
                    map_inliers = corr_inliers
                    health.record_match_success(corr_conf)
            else:
                lost_frames += 1
                health.record_match_failure()
                if nav_state == NAV_LOCK:
                    if lost_frames > MAP_LOCK_HOLD_FRAMES:
                        nav_state = NAV_DR
                if lost_frames >= RECOVERY_MATCH_LOST_FRAMES:
                    main_confirmed_lock = False

            est_lat, est_lon = kf.position

            nav_state_str = _nav_state_label(nav_state, current_alt, args.match_alt_min)

            # Compute error
            error_m = None
            if est_lat is not None and gt_lat is not None:
                error_m = haversine_distance_m(gt_lat, gt_lon, est_lat, est_lon)
                errors_for_summary.append(error_m)

            # ── Phase 3: OUTPUT ──────────────────────────────────────────

            # 3A. NMEA injection (5Hz = every 6th frame at 30Hz)
            if injector and est_lat is not None and est_lon is not None:
                nmea_counter += 1
                if nmea_counter % 6 == 0:
                    sentences = build_position_sentences(
                        lat=est_lat, lon=est_lon, altitude_m=current_alt,
                        true_track_deg=current_heading,
                        fix_quality=cfg.nmea_fix_quality,
                        num_satellites=cfg.nmea_num_sats)
                    injector.enqueue_batch(sentences)
                    health.record_nmea_sent()

            # 3B. CSV logging
            csv_writer.writerow({
                "frame_index": frame_count,
                "timestamp_ms": srt_hardware_ts_ms if telem is not None else ts_ms,
                "gt_lat": f"{gt_lat:.7f}" if gt_lat else "",
                "gt_lon": f"{gt_lon:.7f}" if gt_lon else "",
                "gt_alt": f"{gt_alt:.1f}" if gt_alt else "",
                "gt_heading": f"{gt_heading:.1f}" if gt_heading is not None else "",
                "est_lat": f"{est_lat:.7f}" if est_lat else "",
                "est_lon": f"{est_lon:.7f}" if est_lon else "",
                "error_m": f"{error_m:.2f}" if error_m is not None else "",
                "heading_source": heading_source,
                "nav_state": nav_state_str,
                "map_confidence": f"{confidence:.3f}",
                "map_inliers": map_inliers,
            })

            # 3C. UDP JSON telemetry (every processed frame, headless-safe)
            if udp_broadcaster is not None and est_lat is not None and est_lon is not None:
                udp_broadcaster.send({
                    "lat": est_lat,
                    "lon": est_lon,
                    "alt": current_alt,
                    "heading": current_heading,
                    "pitch": pitch_deg,
                    "roll": roll_deg,
                    "map_confidence": confidence,
                    "nav_state": nav_state_str,
                    "timestamp_ms": srt_hardware_ts_ms if telem is not None else ts_ms,
                    "error_m": error_m if error_m is not None else 0.0,
                })

            # 3D. Display overlay
            if args.display and est_lat is not None:
                _draw_overlay(frame, frame_count, ts_ms,
                              gt_lat, gt_lon, est_lat, est_lon,
                              error_m, current_alt, current_heading,
                              heading_source, nav_state_str,
                              time.monotonic() - t_loop)
                cv2.imshow("MOONFLYER Navigation", frame)
                if cv2.waitKey(1) & 0xFF == 27:
                    logger.info("ESC pressed — stopping.")
                    break

            # Loop timing
            elapsed_ms = (time.monotonic() - t_loop) * 1000
            health.record_loop_time(elapsed_ms)

            # Throttle to match video FPS in video mode to keep matcher-VO in sync
            if is_video:
                target_delay_ms = 1000.0 / frame_src.fps
                sleep_ms = target_delay_ms - elapsed_ms
                if sleep_ms > 0:
                    time.sleep(sleep_ms / 1000.0)

            if frame_count % 100 == 0:
                logger.info("Frame %d | est=(%.6f,%.6f) | err=%s | nav=%d | %.1fms",
                            frame_count,
                            est_lat or 0, est_lon or 0,
                            f"{error_m:.1f}m" if error_m else "N/A",
                            nav_state, elapsed_ms)

    except Exception as exc:
        logger.exception("Fatal error in pipeline: %s", exc)
    finally:
        # Cleanup
        csv_fh.close()

        run_summary: Optional[RunSummary] = None
        html_path: Optional[str] = None
        if args.export_html:
            try:
                html_path = csv_path.replace(".csv", ".html")
                generate_postflight_map(csv_path, html_path, every=1, waypoints_path=args.waypoints)
                logger.info("Interactive HTML map generated: %s", html_path)
            except Exception as e:
                logger.error("Failed to generate HTML map: %s", e)

        if is_video and errors_for_summary:
            health_report = health.get_report()
            run_summary = summary_from_errors(
                errors_for_summary,
                frame_count,
                fov_deg=active_fov,
                terrain_matching=not disable_terrain_matching,
                csv_path=csv_path,
                map_locks=health_report.get("successful_matches", 0),
                html_path=html_path,
            )
            if run_summary:
                _print_summary(run_summary)

        frame_src.stop()
        if args.display:
            cv2.destroyAllWindows()
        _shutdown_matcher(matcher_proc, matcher_queue)
        if injector:
            injector.stop()
        if udp_broadcaster:
            udp_broadcaster.stop()
        health.log_report()
        logger.info("Pipeline shutdown complete. CSV: %s", csv_path)

        return run_summary


# ═════════════════════════════════════════════════════════════════════════════
# PHASE 3 — OUTPUT HELPERS
# ═════════════════════════════════════════════════════════════════════════════

def _draw_overlay(frame, frame_idx, ts_ms,
                  gt_lat, gt_lon, est_lat, est_lon,
                  error_m, alt_m, heading, heading_src,
                  nav_state_str, loop_time_s) -> None:
    """Draw telemetry overlay on frame for --display mode."""
    h, w = frame.shape[:2]
    y = 30
    dy = 22
    font = cv2.FONT_HERSHEY_SIMPLEX
    fs = 0.5

    # Nav state label (supports ALT_GATE suffix)
    sc = (80, 240, 80) if "MAP_LOCK" in nav_state_str else (
        (50, 200, 255) if "DR" in nav_state_str else (80, 80, 240)
    )
    cv2.putText(frame, nav_state_str, (10, y), font, 0.55, sc, 2); y += dy

    # GT (green)
    if gt_lat is not None:
        cv2.putText(frame, f"GT:  {gt_lat:.6f}, {gt_lon:.6f}",
                    (10, y), font, fs, (80, 240, 80), 1); y += dy

    # EST (yellow)
    cv2.putText(frame, f"EST: {est_lat:.6f}, {est_lon:.6f}",
                (10, y), font, fs, (80, 255, 255), 1); y += dy

    # Error (red if > 100m)
    if error_m is not None:
        ec = (80, 80, 240) if error_m > 100 else (200, 200, 200)
        cv2.putText(frame, f"ERR: {error_m:.1f}m", (10, y), font, fs, ec, 1)
    y += dy

    # Alt, heading
    cv2.putText(frame, f"ALT: {alt_m:.1f}m  HDG: {heading:.1f} [{heading_src}]",
                (10, y), font, fs, (200, 200, 200), 1); y += dy
    cv2.putText(frame, f"F:{frame_idx} T:{ts_ms}ms L:{loop_time_s*1000:.0f}ms",
                (10, y), font, fs, (150, 150, 150), 1)


def _print_summary(summary: RunSummary) -> None:
    """Print end-of-run accuracy summary and append SUMMARY row to CSV."""
    logger.info("=" * 60)
    logger.info("END-OF-RUN ACCURACY SUMMARY")
    logger.info("=" * 60)
    logger.info("  Mode             : %s @ %.0f° FOV", summary.mode_label, summary.fov_deg)
    logger.info("  Frames processed : %d", summary.frame_count)
    logger.info("  Frames with GT   : %d", summary.frames_with_gt)
    logger.info("  Mean error       : %.2f m", summary.mean_err_m)
    logger.info("  Max error        : %.2f m", summary.max_err_m)
    logger.info("  RMSE             : %.2f m", summary.rmse_m)
    logger.info("  Final error      : %.2f m", summary.final_err_m)
    logger.info("  Within 10m       : %.1f%%", summary.pct_within_10m)
    logger.info("  Within 50m       : %.1f%%", summary.pct_within_50m)
    logger.info("  Within 100m      : %.1f%%", summary.pct_within_100m)
    logger.info("  Map locks        : %d", summary.map_locks)
    logger.info("  Results saved to : %s", summary.csv_path)
    logger.info("=" * 60)
    try:
        append_summary_row(summary.csv_path, summary)
    except Exception as e:
        logger.error("Failed to append summary row to CSV: %s", e)


def _shutdown_matcher(proc, q) -> None:
    """Graceful poison-pill shutdown of background matcher."""
    if q is not None:
        try:
            while not q.empty():
                try:
                    q.get_nowait()
                except queue.Empty:
                    break
            q.put(None, timeout=2.0)
        except Exception:
            pass
    if proc is not None:
        try:
            proc.join(timeout=5.0)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=2.0)
        except Exception:
            pass
    if q is not None:
        try:
            q.close()
            q.join_thread()
        except Exception:
            pass


# ── Entry point ──────────────────────────────────────────────────────────────

def main() -> None:
    global _SHUTDOWN

    try:
        multiprocessing.set_start_method('spawn', force=True)
    except RuntimeError:
        pass

    args = parse_args()
    setup_logging(
        level="DEBUG" if args.debug else CONFIG.log_level,
        log_file=CONFIG.log_file)
    try:
        _apply_sweep_fov_args(args)
    except ValueError as exc:
        logger.error("%s", exc)
        sys.exit(2)

    extracted_bbox = get_bbox_from_mbtiles(args.db)
    if extracted_bbox:
        app_config.flight_test_bbox = extracted_bbox
        CONFIG.flight_test_bbox = extracted_bbox
        logger.info("[Init] Successfully loaded coordinates from %s", args.db)
    else:
        logger.error("[Init] CRITICAL: Failed to load bounds from %s. Exiting.", args.db)
        sys.exit(1)

    ok = validate_config(CONFIG, db_path=args.db)
    if not ok:
        logger.error("Config validation failed — aborting.")
        sys.exit(1)

    app_config.current_fov = (
        args.fov if args.fov is not None else app_config.DEFAULT_CAMERA_FOV_DEG
    )
    CONFIG.camera_fov_deg = app_config.current_fov

    fovs_to_run = _resolve_fovs_to_run(args)
    session_ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    if args.benchmark:
        bench_ts = session_ts
        bench_results: list[RunSummary] = []
        tm_modes = [True] if args.disable_terrain_matching else [False, True]
        for fov in fovs_to_run:
            for disable_tm in tm_modes:
                _SHUTDOWN = False
                app_config.current_fov = fov
                CONFIG.camera_fov_deg = fov
                mode = "vo" if disable_tm else "tm"
                csv_path = _resolve_out_path(
                    args, fov, benchmark_ts=bench_ts, mode=mode,
                )
                logger.info(
                    "BENCHMARK run: FOV=%.0f° mode=%s → %s",
                    fov, mode.upper(), csv_path,
                )
                summary = run_pipeline(
                    args,
                    fov_deg=fov,
                    disable_terrain_matching=disable_tm,
                    csv_path_override=csv_path,
                )
                if summary:
                    bench_results.append(summary)
        if bench_results:
            html_out = args.benchmark_html or f"logs/benchmark_{bench_ts}.html"
            out_path = generate_benchmark_report(
                bench_results,
                html_out,
                source=args.source,
                db=args.db,
                limit=args.limit,
            )
            logger.info("Benchmark comparison HTML: %s", out_path)
            logger.info(
                "Benchmark CSVs: %s",
                ", ".join(r.csv_path for r in bench_results),
            )
            if args.sweep_fov is not None:
                _log_fov_sweep_winner(bench_results)
        else:
            logger.error("Benchmark produced no results.")
            sys.exit(1)
        return

    for fov in fovs_to_run:
        _SHUTDOWN = False
        app_config.current_fov = fov
        CONFIG.camera_fov_deg = fov
        run_pipeline(
            args,
            fov_deg=fov,
            disable_terrain_matching=args.disable_terrain_matching,
            session_ts=session_ts,
        )
        logger.info("[%g° FOV] --- Pipeline Run Complete ---", fov)


if __name__ == "__main__":
    main()
