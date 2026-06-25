"""
vision_pipeline/pipeline.py — Decoupled Multiprocessing VIO Pipeline.

FIX 6: Multiprocessing State Machine & Re-Anchoring Loop.

Orchestrates the main flight process (low-latency LK tracking + NMEA output)
and the background matching process (heavy SuperPoint/LightGlue search)
using shared memory communication and backward-looking re-anchoring logic.

SHARED MEMORY CORRECTION BUFFER:
  Layout (10 doubles = 80 bytes):
    Index 0: Latitude (float64)
    Index 1: Longitude (float64)
    Index 2: Confidence (float64)
    Index 3: Timestamp_us (float64)
    Index 4: Heading (float64)
    Index 5: Scale (float64)
    Index 6: Altitude (float64)
    Index 7: Pitch_rad (float64)
    Index 8: Roll_rad (float64)
    Index 9: Inliers (float64, cast to int)

  Protected by multiprocessing.Lock.

STATE VARIABLE:
  nav_state = multiprocessing.Value('B', 0)
  Both processes read nav_state every cycle.

PROCESS ARCHITECTURE:
  MAIN PROCESS:
    - Camera capture at ~30Hz
    - LK Optical Flow dead-reckoning (Fix 2)
    - Reads correction buffer every frame
    - Applies re-anchoring when new fix arrives
    - Writes synthetic NMEA to ArduPilot

  BACKGROUND PROCESS:
    - Receives frames via multiprocessing.Queue (maxsize=4)
    - Runs bootstrap or tile search based on nav_state
    - Runs homography decomposition on matches (Fix 1)
    - Writes complete state update to shared memory buffer
"""

import collections
import logging
import multiprocessing
import os
import queue
import struct
import time
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from config import (
    NAV_STATE_BOOTSTRAPPING,
    NAV_STATE_MAP_LOCK,
    NAV_STATE_DEAD_RECKONING,
    GATE_RECOVERY_CONFIDENCE,
    GATE_RECOVERY_INLIERS,
    LK_HISTORY_MAXLEN,
)

# REQUIRES: pip install numpy opencv-python
logger = logging.getLogger(__name__)


# ── SHARED MEMORY CORRECTION BUFFER (expanded for Fix 1/6) ──────────────────

SHARED_BUFFER_SIZE = 10  # Number of float64 elements

class SharedCorrectionBuffer:
    """
    Thread-safe and process-safe communication buffer for absolute position
    and full pose updates from the background matcher process.

    Buffer layout (10 × float64 = 80 bytes):
      [0] lat, [1] lon, [2] confidence, [3] timestamp_us,
      [4] heading, [5] scale, [6] altitude, [7] pitch_rad,
      [8] roll_rad, [9] inliers
    """
    def __init__(self, shared_array: multiprocessing.Array, lock: multiprocessing.Lock):
        self._array = shared_array
        self._lock = lock

    def write(
        self,
        lat: float,
        lon: float,
        confidence: float,
        timestamp_us: float,
        heading: float,
        scale: float,
        altitude: float = 0.0,
        pitch_rad: float = 0.0,
        roll_rad: float = 0.0,
        inliers: int = 0,
    ) -> None:
        """Write a complete navigation state update to shared memory."""
        with self._lock:
            self._array[0] = lat
            self._array[1] = lon
            self._array[2] = confidence
            self._array[3] = timestamp_us
            self._array[4] = heading
            self._array[5] = scale
            self._array[6] = altitude
            self._array[7] = pitch_rad
            self._array[8] = roll_rad
            self._array[9] = float(inliers)

    def read(self) -> Tuple[float, float, float, float, float, float,
                            float, float, float, int]:
        """Read the latest navigation state from shared memory."""
        with self._lock:
            return (
                self._array[0],   # lat
                self._array[1],   # lon
                self._array[2],   # confidence
                self._array[3],   # timestamp_us
                self._array[4],   # heading
                self._array[5],   # scale
                self._array[6],   # altitude
                self._array[7],   # pitch_rad
                self._array[8],   # roll_rad
                int(self._array[9]),  # inliers
            )

    def read_legacy(self) -> Tuple[float, float, float, float, float, float]:
        """Backward-compatible 6-element read for existing consumers."""
        with self._lock:
            return (
                self._array[0],   # lat
                self._array[1],   # lon
                self._array[2],   # confidence
                self._array[3],   # timestamp_us
                self._array[4],   # heading
                self._array[5],   # scale
            )


# ── ROLLING HISTORY & RE-ANCHORING (Fix 6) ───────────────────────────────────

class ReAnchoredOdometry:
    """
    Manages relative dead-reckoning position accumulation and retroactively
    applies absolute correction updates to resolve latency mismatch.

    RE-ANCHORING ALGORITHM:
      When main process detects a new fix at timestamp T_fix:
        1. Find the LK delta history entry closest to T_fix
        2. Set anchor: lat, lon, alt, heading = fix values
        3. Re-integrate all LK deltas from T_fix forward to now
        4. Result accounts for all motion during matcher latency
    """
    def __init__(self, maxlen: int = 10000) -> None:
        self._history = collections.deque(maxlen=maxlen)
        self._current_lat: Optional[float] = None
        self._current_lon: Optional[float] = None
        self._lock = multiprocessing.Lock()

    def reset(self, lat: float, lon: float, timestamp_us: int = 0) -> None:
        """Reset the system to new starting coordinates."""
        with self._lock:
            self._current_lat = lat
            self._current_lon = lon
            self._history.clear()
            self._history.append((timestamp_us, lat, lon))

    def update_relative(self, timestamp_us: int, delta_lat: float, delta_lon: float) -> Tuple[float, float]:
        """Incorporate a relative movement step and store in history."""
        with self._lock:
            if self._current_lat is None or self._current_lon is None:
                raise RuntimeError("ReAnchoredOdometry: Cannot update before seeding.")
            
            self._current_lat += delta_lat
            self._current_lon += delta_lon
            self._history.append((timestamp_us, self._current_lat, self._current_lon))
            return self._current_lat, self._current_lon

    def apply_correction(self, target_timestamp_us: int, corr_lat: float, corr_lon: float, current_timestamp_us: Optional[int] = None) -> Tuple[float, float]:
        """
        Find closest history entry to correction timestamp, calculate
        drift offset, and retroactively apply to current state.
        """
        with self._lock:
            if not self._history:
                logger.warning("ReAnchoredOdometry: History empty. Direct snap.")
                self._current_lat = corr_lat
                self._current_lon = corr_lon
                self._history.append((target_timestamp_us, corr_lat, corr_lon))
                return corr_lat, corr_lon

            # Find closest history entry
            closest_idx = -1
            min_diff = float('inf')
            
            for idx, (t, _, _) in enumerate(self._history):
                diff = abs(t - target_timestamp_us)
                if diff < min_diff:
                    min_diff = diff
                    closest_idx = idx

            if closest_idx == -1:
                logger.warning("ReAnchoredOdometry: No matching timestamp found.")
                return self._current_lat, self._current_lon

            if min_diff > 5_000_000:  # FIX 2: widened from 1.5s to 5.0s for recovery
                logger.warning(
                    "ReAnchoredOdometry: Target timestamp %d is too far from closest historical "
                    "entry (diff: %.1f ms). Discarding stale correction.",
                    target_timestamp_us, min_diff / 1000.0
                )
                return self._current_lat, self._current_lon

            t_hist, lat_hist, lon_hist = self._history[closest_idx]
            
            # Calculate spatial drift error
            offset_lat = corr_lat - lat_hist
            offset_lon = corr_lon - lon_hist

            # Apply correction offset to all entries from capture time forward
            new_history = []
            for i in range(len(self._history)):
                t, lat, lon = self._history[i]
                if t >= t_hist:
                    new_history.append((t, lat + offset_lat, lon + offset_lon))
                else:
                    new_history.append((t, lat, lon))
            
            self._history.clear()
            self._history.extend(new_history)

            self._current_lat += offset_lat
            self._current_lon += offset_lon
            
            latency_ms = 0.0
            if current_timestamp_us is not None:
                latency_ms = (current_timestamp_us - target_timestamp_us) / 1000.0
            else:
                latency_ms = (time.monotonic() * 1_000_000 - target_timestamp_us) / 1000.0

            logger.info(
                "RE-ANCHOR: offset [lat=%.8f, lon=%.8f] at ts=%d (latency: %.1fms)",
                offset_lat, offset_lon, target_timestamp_us,
                latency_ms,
            )
            
            return self._current_lat, self._current_lon

    @property
    def position(self) -> Tuple[Optional[float], Optional[float]]:
        with self._lock:
            return self._current_lat, self._current_lon


# ── BACKGROUND MATCHER PROCESS (Fix 6) ───────────────────────────────────────

def matcher_process_worker(
    frame_queue: multiprocessing.Queue,
    shared_array: multiprocessing.Array,
    lock: multiprocessing.Lock,
    db_paths: list,
    zoom_level: int,
    conf_thresh: float,
    seed_lat: float,
    seed_lon: float,
    camera_fov: float,
    camera_w: int = 1280,
    camera_h: int = 720,
    enable_rotation_check: bool = False,
    flight_area_bbox = None,
    match_alt_min: float = 20.0,  # FIX 3: 20m minimum — below this, GSD mismatch makes matching invalid
) -> None:
    """
    Subprocess entrypoint: queries absolute satellite databases asynchronously
    and returns complete navigation state updates (including altitude, heading,
    pitch, roll from homography decomposition) to the main process.

    Args:
        frame_queue:    multiprocessing.Queue for receiving frames.
        shared_array:   multiprocessing.Array('d', SHARED_BUFFER_SIZE) for output.
        lock:           multiprocessing.Lock for shared_array protection.
        db_paths:       List of .mbtiles or .pkl database paths.
        zoom_level:     Tile zoom level.
        conf_thresh:    Minimum confidence threshold for acceptance.
        seed_lat:       Initial latitude seed.
        seed_lon:       Initial longitude seed.
        camera_fov:     Camera horizontal FOV in degrees.
        camera_w:       Camera width in pixels.
        camera_h:       Camera height in pixels.
        enable_rotation_check: Enable 4-way rotation search.
        flight_area_bbox: Optional BoundingBox constraint.
        match_alt_min: Minimum relative altitude (m) to enable map matching.

    Raises:
        Never raises — all exceptions caught internally.
    """
    # Initialize logging for spawn process
    from utils.logger import setup_logging
    setup_logging(level="INFO")
    logger.info("[MATCHER] match_alt_min=%.1f m", match_alt_min)

    # Delay imports to prevent CUDA runtime issues during fork
    import math
    import torch
    from vision_pipeline.multi_db_search import MultiDatabaseSearch, load_databases
    from vision_pipeline.homography import HomographyDecomposer

    logger.info("[MATCHER] Process started. DB paths: %s", db_paths)

    import config as app_config
    app_config.current_fov = camera_fov
    
    # Initialize database connections for this process
    stores = load_databases(db_paths)
        
    searcher = MultiDatabaseSearch(
        databases=stores,
        zoom=zoom_level,
        camera_fov_deg=camera_fov,
        camera_w=camera_w,
        camera_h=camera_h,
        confidence_threshold=conf_thresh,
        lat_hint=seed_lat,
        enable_rotation_check=enable_rotation_check,
        flight_area_bbox=flight_area_bbox,
    )
    searcher.seed(seed_lat, seed_lon)

    # Initialize homography decomposer (FOV via config.current_fov set above)
    decomposer = HomographyDecomposer(
        zoom=zoom_level,
        image_width=camera_w,
        image_height=camera_h,
    )
    
    from map_database.tile_math import lat_lon_to_tile
    from config import (
        MIN_RECOVERY_MATCH_ALT_M,
        RECOVERY_MATCH_LOST_FRAMES,
        SEARCH_VO_CENTER_MAX_LOST_FRAMES,
    )
    buffer = SharedCorrectionBuffer(shared_array, lock)
    
    while True:
        try:
            task = frame_queue.get(timeout=1.0)
            if task is None:
                logger.info("[MATCHER] Shutdown signal received.")
                break
                
            timestamp_us, frame, alt_m, heading_deg, vo_lat, vo_lon = task[:6]
            hint_lat = task[6] if len(task) > 6 else None
            hint_lon = task[7] if len(task) > 7 else None
            main_lost_frames = task[8] if len(task) > 8 else searcher._lost_frames
            last_lock_lat = task[9] if len(task) > 9 else None
            last_lock_lon = task[10] if len(task) > 10 else None
            hw_pitch_deg = task[11] if len(task) > 11 else None
            hw_roll_deg = task[12] if len(task) > 12 else None
            main_confirmed_lock = task[13] if len(task) > 13 else False

            lost = max(searcher._lost_frames, main_lost_frames)

            # Search centre: seed / last map lock / VO only — never SRT/GPS position.
            use_vo_center = (
                main_confirmed_lock
                and vo_lat is not None and vo_lon is not None
                and lost < SEARCH_VO_CENTER_MAX_LOST_FRAMES
            )
            if use_vo_center:
                search_lat, search_lon = vo_lat, vo_lon
                search_strategy = "visual_odometry"
            elif (
                main_confirmed_lock
                and last_lock_lat is not None
                and last_lock_lon is not None
                and lost >= RECOVERY_MATCH_LOST_FRAMES
            ):
                search_lat, search_lon = last_lock_lat, last_lock_lon
                search_strategy = "last_lock"
            elif vo_lat is not None and vo_lon is not None and lost >= RECOVERY_MATCH_LOST_FRAMES:
                search_lat, search_lon = vo_lat, vo_lon
                search_strategy = "vo_recovery"
            else:
                search_lat, search_lon = seed_lat, seed_lon
                search_strategy = "seed"

            tile_x, tile_y = lat_lon_to_tile(search_lat, search_lon, zoom_level)
            searcher._update_position(
                (search_lat, search_lon), 0.0, tile_x, tile_y,
                search_strategy,
            )

            recovery_low_alt = (
                alt_m >= MIN_RECOVERY_MATCH_ALT_M
                and lost >= RECOVERY_MATCH_LOST_FRAMES
            )
            if alt_m < match_alt_min and not recovery_low_alt:
                search_res = None
            else:
                search_res = searcher.search(
                    frame, altitude_m=alt_m, heading_deg=heading_deg
                )
            
            if search_res is not None:
                cand_lat, cand_lon, cand_conf, _, cand_debug = search_res
                if True:
                    cand_heading = cand_debug.get("heading_deg", heading_deg)
                    cand_scale = cand_debug.get("scale", 1.0)
                    cand_inliers = cand_debug.get("n_inliers", 0)
                    cand_H = cand_debug.get("H", None)
                    cand_rot = cand_debug.get("rot_deg", 0.0)

                    # Homography validates position; attitude comes from hardware/SRT when provided
                    decomp_alt = alt_m
                    decomp_pitch = (
                        math.radians(hw_pitch_deg)
                        if hw_pitch_deg is not None else 0.0
                    )
                    decomp_roll = (
                        math.radians(hw_roll_deg)
                        if hw_roll_deg is not None else 0.0
                    )
                    decomp_heading = heading_deg

                    if cand_H is not None:
                        tile_x_match, tile_y_match = lat_lon_to_tile(
                            cand_lat, cand_lon, zoom_level
                        )
                        matched_tile_img = cand_debug.get("matched_tile_img")
                        comp_w = matched_tile_img.shape[1] if matched_tile_img is not None else 256
                        comp_h = matched_tile_img.shape[0] if matched_tile_img is not None else 256
                        decomp = decomposer.decompose_homography(
                            cand_H, tile_x_match, tile_y_match,
                            n_inliers=cand_inliers,
                            match_confidence=cand_conf,
                            rot_deg=cand_rot,
                            heading_est=heading_deg,
                            target_w=cand_debug.get("target_w"),
                            target_h=cand_debug.get("target_h"),
                            composite_w=comp_w,
                            composite_h=comp_h,
                            expected_alt=alt_m,
                        )
                        if decomp is None:
                            logger.warning("[MATCHER] REJECTED match: homography decomposition failed.")
                            continue
                        
                        alt_err = abs(decomp["alt"] - alt_m)
                        if alt_m > 15.0 and (alt_err / alt_m) > 0.35:
                            logger.warning(
                                "[MATCHER] REJECTED match due to altitude consistency check: "
                                "decomp_alt=%.1fm, expected_alt=%.1fm (err=%.1fm, %.1f%%)",
                                decomp["alt"], alt_m, alt_err, (alt_err / alt_m) * 100.0
                            )
                            continue

                        decomp_alt = alt_m
                        decomp_heading = heading_deg
                        if hw_pitch_deg is not None:
                            decomp_pitch = math.radians(hw_pitch_deg)
                        else:
                            decomp_pitch = decomp["pitch"]
                        if hw_roll_deg is not None:
                            decomp_roll = math.radians(hw_roll_deg)
                        else:
                            decomp_roll = decomp["roll"]
                        
                        from map_database.tile_math import haversine_distance_m
                        dist_diff = haversine_distance_m(cand_lat, cand_lon, decomp["lat"], decomp["lon"])
                        logger.info(
                            "[MATCHER] Decomposition: alt=%.1fm heading=%.1f° "
                            "pitch=%.2f° roll=%.2f° | diff=%.2fm",
                            decomp_alt, decomp_heading,
                            decomp_pitch * 57.2958, decomp_roll * 57.2958,
                            dist_diff,
                        )

                    # Write complete state to shared memory
                    buffer.write(
                        lat=cand_lat,
                        lon=cand_lon,
                        confidence=cand_conf,
                        timestamp_us=float(timestamp_us),
                        heading=decomp_heading,
                        scale=cand_scale,
                        altitude=decomp_alt,
                        pitch_rad=decomp_pitch,
                        roll_rad=decomp_roll,
                        inliers=cand_inliers,
                    )
                    logger.debug(
                        "[MATCHER] Match: lat=%.6f lon=%.6f conf=%.2f "
                        "alt=%.1fm heading=%.1f°",
                        cand_lat, cand_lon, cand_conf, decomp_alt, decomp_heading,
                    )
                    
        except queue.Empty:
            continue
        except Exception as e:
            logger.error("[MATCHER] Error: %s", e, exc_info=True)
            time.sleep(0.1)

    # Graceful cleanup
    try:
        import threading
        tl = threading.local()
        if hasattr(tl, "connections"):
            for path, conn in tl.connections.items():
                try:
                    conn.close()
                except Exception:
                    pass
    except Exception:
        pass

    # Drain queue
    try:
        while not frame_queue.empty():
            frame_queue.get_nowait()
    except Exception:
        pass

    logger.info("[MATCHER] Process shutdown complete.")
