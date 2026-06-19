"""
vision_pipeline/image_capture.py — Camera Capture Thread.

Supports two backends:
  1. picamera2 (MIPI CSI) — preferred on Radxa / RPi
  2. cv2.VideoCapture (USB fallback)

The latest frame is always available via get_latest_frame().
The capture thread runs independently at the camera's native frame rate.
"""

import logging
import threading
import time
from typing import Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class CaptureThread:
    """
    Background capture thread that continuously reads frames from the camera.

    The main loop calls get_latest_frame() to retrieve the most recent frame
    without blocking on I/O. Thread-safe via a Lock.

    Args:
        camera_type:   "MIPI CSI" or "USB".
        camera_index:  VideoCapture device index (USB only).
        width:         Desired capture width in pixels.
        height:        Desired capture height in pixels.
        fps:           Desired capture frame rate (hint only).
    """

    def __init__(
        self,
        camera_type: str = "MIPI CSI",
        camera_index: int | str = 0,
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
    ) -> None:
        if isinstance(camera_index, str):
            self._camera_type = "VIDEO"
        else:
            self._camera_type = camera_type.upper()
        self._camera_index = camera_index
        self._width = width
        self._height = height
        self._fps = fps

        self._lock = threading.Lock()
        self._latest_frame: Optional[np.ndarray] = None
        self._frame_count: int = 0
        self._running: bool = False
        self._thread: Optional[threading.Thread] = None
        self._capture_fps: float = 0.0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Initialize the camera and start the background capture thread."""
        if self._running:
            logger.warning("CaptureThread already running.")
            return

        self._running = True
        self._thread = threading.Thread(
            target=self._run,
            name="CaptureThread",
            daemon=True,
        )
        self._thread.start()
        logger.info(
            "CaptureThread started (%s, %dx%d @ %d FPS).",
            self._camera_type, self._width, self._height, self._fps,
        )

    def stop(self) -> None:
        """Signal the capture thread to stop and wait for it to exit."""
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        logger.info("CaptureThread stopped.")

    def get_latest_frame(self) -> Optional[np.ndarray]:
        """
        Retrieve the most recent captured frame.

        Returns:
            BGR NumPy array (H, W, 3) or None if no frame has been captured yet.
        """
        with self._lock:
            return self._latest_frame.copy() if self._latest_frame is not None else None

    @property
    def frame_count(self) -> int:
        """Total number of frames captured since start()."""
        return self._frame_count

    @property
    def capture_fps(self) -> float:
        """Measured capture frame rate (rolling average)."""
        return self._capture_fps

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _run(self) -> None:
        """Main capture loop — runs in background thread."""
        if self._camera_type == "VIDEO":
            self._run_opencv()
        elif self._camera_type == "MIPI CSI":
            self._run_picamera2()
        else:
            self._run_opencv()

    def _run_picamera2(self) -> None:
        """Capture loop using the picamera2 library (MIPI CSI)."""
        try:
            from picamera2 import Picamera2  # type: ignore
        except ImportError:
            logger.warning(
                "picamera2 not installed — falling back to cv2.VideoCapture."
            )
            self._run_opencv()
            return

        camera = Picamera2()
        config = camera.create_preview_configuration(
            main={"size": (self._width, self._height), "format": "BGR888"}
        )
        camera.configure(config)
        camera.start()
        logger.info("picamera2 initialized.")

        t_prev = time.monotonic()
        fps_alpha = 0.1  # EMA coefficient

        try:
            while self._running:
                frame: np.ndarray = camera.capture_array("main")
                t_now = time.monotonic()
                dt = max(t_now - t_prev, 1e-6)
                self._capture_fps = (1.0 - fps_alpha) * self._capture_fps + fps_alpha / dt
                t_prev = t_now

                with self._lock:
                    self._latest_frame = frame
                self._frame_count += 1
        finally:
            camera.stop()
            logger.info("picamera2 released.")

    def _run_opencv(self) -> None:
        """Capture loop using cv2.VideoCapture (USB or fallback)."""
        cap = cv2.VideoCapture(self._camera_index)
        if not cap.isOpened():
            logger.error(
                "cv2.VideoCapture(%s) failed to open. Check camera connection or file path.",
                str(self._camera_index),
            )
            self._running = False
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._height)
        cap.set(cv2.CAP_PROP_FPS, self._fps)

        actual_w = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        actual_h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        logger.info("OpenCV capture opened: %.0f×%.0f", actual_w, actual_h)

        t_prev = time.monotonic()
        fps_alpha = 0.1

        try:
            while self._running:
                ret, frame = cap.read()
                if not ret:
                    logger.warning("cv2.VideoCapture read failed — skipping frame.")
                    time.sleep(0.01)
                    continue

                t_now = time.monotonic()
                dt = max(t_now - t_prev, 1e-6)
                self._capture_fps = (1.0 - fps_alpha) * self._capture_fps + fps_alpha / dt
                t_prev = t_now

                with self._lock:
                    self._latest_frame = frame
                self._frame_count += 1
        finally:
            cap.release()
            logger.info("cv2.VideoCapture released.")
