"""
tests/video_streamer.py — Zero-Latency Async Video Streamer for Benchmarking.

Producer-Consumer architecture using queue.Queue(maxsize=1).
The capture thread aggressively drops stale frames so the algorithm
only ever processes the MOST RECENT frame — simulating real-time pressure.

Supports:
  - MP4 files via GStreamer mppvideodec (Radxa Cubie A7Z / Rockchip)
  - Live camera via GStreamer v4l2src
  - Automatic OpenCV fallback when GStreamer is unavailable

The absolute frame index is tracked so ground_truth.csv lookups remain
accurate even when frames are dropped.
"""

import logging
import os
import platform
import queue
import threading
import time
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class TimestampedFrame:
    """A video frame bundled with its absolute source index."""
    frame: np.ndarray          # BGR image
    frame_index: int           # 1-based absolute index in the source video
    timestamp_ms: float        # presentation timestamp in milliseconds
    captured_at: float         # time.monotonic() when frame was read


class AsyncVideoStreamer:
    """
    Asynchronous video capture with configurable frame-dropping.

    Two modes:
      - realtime=True  (live camera): queue(maxsize=1), aggressively drops
        stale frames so the consumer always gets the freshest frame.
      - realtime=False (MP4 file): queue is unbounded, the capture thread
        blocks when the queue is full, so EVERY frame is processed.

    Args:
        source:       Path to MP4 file, or camera index (int), or
                      device path string (e.g. "/dev/video0").
        use_gstreamer: Attempt GStreamer hardware-accelerated pipeline.
        loop_video:   If True, loop the video file when it ends.
        realtime:     If True, drop frames aggressively (live camera).
                      If False, process every frame (MP4 file testing).
    """

    def __init__(
        self,
        source: int | str,
        use_gstreamer: bool = True,
        loop_video: bool = False,
        realtime: bool = False,
        srt_path: Optional[str] = None,
    ) -> None:
        if isinstance(source, int):
            self.cap = cv2.VideoCapture(source)
            self.source_mode = "camera"
        elif isinstance(source, str) and os.path.isfile(source):
            self.cap = cv2.VideoCapture(source)
            self.source_mode = "video"
        else:
            raise ValueError(f"Invalid source: {source}")

        self._source = source
        self._use_gstreamer = use_gstreamer
        self._loop_video = loop_video
        self._realtime = realtime
        self._srt_path = srt_path
        self._srt_source = None
        if srt_path is not None and os.path.exists(srt_path):
            try:
                from vision_pipeline.srt_parser import SRTTelemetrySource
                self._srt_source = SRTTelemetrySource(srt_path)
            except Exception as e:
                logger.warning("[STREAMER] Could not load SRT for timestamps: %s", e)

        # Add self.fps from cap.get(cv2.CAP_PROP_FPS) on init.
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        # Add self.frame_index counter
        self.frame_index = 0

        # realtime=True  → maxsize=1, drop stale frames
        # realtime=False → large buffer, process every frame
        buf_size = 1 if realtime else 2048
        self._queue: queue.Queue[TimestampedFrame] = queue.Queue(maxsize=buf_size)
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()

        # Statistics
        self._total_read: int = 0
        self._total_dropped: int = 0
        self._total_consumed: int = 0
        self._cap: Optional[cv2.VideoCapture] = self.cap

        # Video metadata (populated after start)
        self.width: int = 0
        self.height: int = 0
        self.total_frames: int = 0  # 0 for live camera

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def start(self) -> bool:
        """Open the video source and start the capture thread."""
        if self._cap is None or not self._cap.isOpened():
            self._cap = self._open_capture()
        if self._cap is None or not self._cap.isOpened():
            logger.error("Failed to open video source: %s", self._source)
            return False

        self.fps = self._cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.total_frames = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # Dynamically compute true FPS from SRT telemetry to avoid nominal framerate errors
        if self.source_mode == "video" and self._srt_path is not None and os.path.exists(self._srt_path):
            try:
                from vision_pipeline.srt_parser import SRTTelemetrySource
                telem = SRTTelemetrySource(self._srt_path)
                if telem.entries:
                    duration_ms = telem.entries[-1].timestamp_ms - telem.entries[0].timestamp_ms
                    if duration_ms > 0 and self.total_frames > 0:
                        calculated_fps = (self.total_frames / duration_ms) * 1000.0
                        logger.info(
                            "[STREAMER] Calculated true FPS from SRT: %.2f (OpenCV reported: %.2f)",
                            calculated_fps, self.fps
                        )
                        self.fps = calculated_fps
            except Exception as e:
                logger.warning("[STREAMER] Could not calculate true FPS from SRT: %s", e)

        mode_str = "REALTIME (drop stale)" if self._realtime else "SEQUENTIAL (every frame)"
        logger.info(
            "[STREAMER] Opened %s — %dx%d @ %.1f FPS, %d frames total, mode=%s",
            self._source, self.width, self.height, self.fps, self.total_frames, mode_str,
        )

        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._capture_loop, name="VideoStreamer", daemon=True
        )
        self._thread.start()
        return True

    def read(self, timeout: float = 5.0) -> Optional[TimestampedFrame]:
        """
        Get the most recent frame (blocking up to timeout seconds).

        Returns None if the stream has ended or timed out.
        """
        try:
            tsf = self._queue.get(timeout=timeout)
            self._total_consumed += 1
            return tsf
        except queue.Empty:
            return None

    def read_with_timestamp(self) -> tuple[bool, Optional[np.ndarray], int]:
        """Read next frame. File mode uses the capture-thread queue (no double-read)."""
        if self.source_mode == "video" and not self._realtime:
            tsf = self.read(timeout=120.0)
            if tsf is None:
                return False, None, 0
            return True, tsf.frame, int(tsf.timestamp_ms)

        ret, frame = self._cap.read()
        if not ret:
            return False, None, 0
        self.frame_index += 1
        ts_ms = self._media_ms_for_frame(self.frame_index)
        return ret, frame, ts_ms

    def _media_ms_for_frame(self, frame_index: int) -> int:
        if self._srt_source is not None and self._srt_source.entries:
            t0 = self._srt_source.entries[0].start_ms
            return int(t0 + (frame_index - 1) * (1000.0 / self.fps))
        return int((frame_index / self.fps) * 1000) if self.fps > 0 else 0

    def stop(self) -> None:
        """Signal the capture thread to stop and release resources."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        if self._cap is not None:
            self._cap.release()
        logger.info(
            "[STREAMER] Stopped. read=%d dropped=%d consumed=%d",
            self._total_read, self._total_dropped, self._total_consumed,
        )

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def dropped_count(self) -> int:
        return self._total_dropped

    # ------------------------------------------------------------------
    # GStreamer pipeline construction
    # ------------------------------------------------------------------

    def _build_gst_pipeline(self) -> Optional[str]:
        """Build a GStreamer pipeline string for the Radxa Cubie A7Z."""
        src = self._source

        # Live camera: /dev/videoN or integer index
        if isinstance(src, int) or (
            isinstance(src, str) and (src.startswith("/dev/video") or src.isdigit())
        ):
            dev = src if isinstance(src, str) and src.startswith("/dev/") else f"/dev/video{src}"
            return (
                f"v4l2src device={dev} ! "
                "video/x-raw,framerate=30/1 ! "
                "videoconvert ! video/x-raw,format=BGR ! "
                "appsink drop=true max-buffers=1"
            )

        # MP4 file: use Rockchip mppvideodec if available
        if isinstance(src, str) and src.lower().endswith((".mp4", ".avi", ".mkv")):
            return (
                f"filesrc location={src} ! "
                "qtdemux ! queue ! h264parse ! "
                "mppvideodec ! "
                "videoconvert ! video/x-raw,format=BGR ! "
                "appsink drop=true max-buffers=1"
            )

        return None

    def _open_capture(self) -> Optional[cv2.VideoCapture]:
        """Try GStreamer first, fall back to standard OpenCV."""
        if self._use_gstreamer:
            pipeline = self._build_gst_pipeline()
            if pipeline:
                logger.info("[STREAMER] Trying GStreamer: %s", pipeline)
                cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
                if cap.isOpened():
                    logger.info("[STREAMER] ✓ GStreamer pipeline active")
                    return cap
                logger.warning("[STREAMER] GStreamer failed — falling back to OpenCV")

        # Standard OpenCV fallback
        src = self._source
        if isinstance(src, str) and src.isdigit():
            src = int(src)
        cap = cv2.VideoCapture(src)
        if cap.isOpened():
            logger.info("[STREAMER] ✓ OpenCV VideoCapture active")
            return cap

        return None

    # ------------------------------------------------------------------
    # Producer thread
    # ------------------------------------------------------------------

    def _capture_loop(self) -> None:
        """Continuously read frames. Behavior depends on self._realtime."""
        frame_index = 0
        is_file = isinstance(self._source, str) and self._source.lower().endswith((".mp4", ".avi", ".mkv"))
        frame_interval = 1.0 / self.fps if self.fps > 0 else 0.0333
        last_frame_time = time.monotonic()

        while not self._stop_event.is_set():
            if self._realtime and is_file:
                # Rate limit file reading to match video FPS in realtime mode
                elapsed = time.monotonic() - last_frame_time
                sleep_time = frame_interval - elapsed
                if sleep_time > 0:
                    time.sleep(sleep_time)
                last_frame_time = time.monotonic()

            ret, frame = self._cap.read()

            if not ret:
                if self._loop_video:
                    self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    frame_index = 0
                    last_frame_time = time.monotonic()
                    continue
                else:
                    logger.info("[STREAMER] End of video reached at frame %d", frame_index)
                    break

            frame_index += 1
            self._total_read += 1
            ts_ms = self._media_ms_for_frame(frame_index)

            tsf = TimestampedFrame(
                frame=frame,
                frame_index=frame_index,
                timestamp_ms=ts_ms,
                captured_at=time.monotonic(),
            )

            if self._realtime:
                # LIVE CAMERA MODE: drop stale frame, replace with fresh one
                try:
                    self._queue.get_nowait()
                    self._total_dropped += 1
                except queue.Empty:
                    pass
                self._queue.put(tsf)
            else:
                # FILE MODE: block until consumer is ready (no drops)
                self._queue.put(tsf)  # blocks if queue is full

        # Signal consumer that stream is done
        self._stop_event.set()


# ── SEQUENTIAL (BLOCKING) VIDEO READER ───────────────────────────────────────

class SequentialVideoReader:
    """
    Blocking, single-threaded video reader for offline testing.

    When --sequential mode is active, this class completely bypasses the
    AsyncVideoStreamer background thread. Every call to read() performs
    a blocking cv2.VideoCapture.read(), so the video feed pauses identically
    with the processing loop — zero frames are ever dropped.

    This fixes the critical bug where the async thread continues reading
    and discarding frames while the main thread is frozen on a 15-25s
    torch.compile CUDAGraph recompilation.

    Usage:
        reader = SequentialVideoReader("flight.mp4")
        reader.start()
        while True:
            tsf = reader.read()
            if tsf is None:
                break
            process(tsf.frame)
        reader.stop()
    """

    def __init__(
        self,
        source: str,
        loop_video: bool = False,
        srt_path: Optional[str] = None,
    ) -> None:
        self._source = source
        self._loop_video = loop_video
        self._srt_path = srt_path
        self._cap: Optional[cv2.VideoCapture] = None
        self._frame_index: int = 0
        self._total_read: int = 0
        self._total_dropped: int = 0
        self._total_consumed: int = 0
        self._running: bool = False
        self._srt_source = None
        if srt_path is not None and os.path.exists(srt_path):
            try:
                from vision_pipeline.srt_parser import SRTTelemetrySource
                self._srt_source = SRTTelemetrySource(srt_path)
            except Exception as e:
                logger.warning("[SEQ-READER] Could not load SRT for timestamps: %s", e)

        # Video metadata (populated after start)
        self.fps: float = 0.0
        self.width: int = 0
        self.height: int = 0
        self.total_frames: int = 0

    def start(self) -> bool:
        """Open the video source. No background thread is created."""
        src = self._source
        if isinstance(src, str) and src.isdigit():
            src = int(src)
        self._cap = cv2.VideoCapture(src)

        if self._cap is None or not self._cap.isOpened():
            logger.error("[SEQ-READER] Failed to open video source: %s", self._source)
            return False

        self.fps = self._cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.total_frames = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # Dynamically compute true FPS from SRT telemetry to avoid nominal framerate errors
        if self._srt_path is not None and os.path.exists(self._srt_path):
            try:
                from vision_pipeline.srt_parser import SRTTelemetrySource
                telem = SRTTelemetrySource(self._srt_path)
                if telem.entries:
                    duration_ms = telem.entries[-1].timestamp_ms - telem.entries[0].timestamp_ms
                    if duration_ms > 0 and self.total_frames > 0:
                        calculated_fps = (self.total_frames / duration_ms) * 1000.0
                        logger.info(
                            "[SEQ-READER] Calculated true FPS from SRT: %.2f (OpenCV reported: %.2f)",
                            calculated_fps, self.fps
                        )
                        self.fps = calculated_fps
            except Exception as e:
                logger.warning("[SEQ-READER] Could not calculate true FPS from SRT: %s", e)
        self._running = True

        logger.info(
            "[SEQ-READER] Opened %s — %dx%d @ %.1f FPS, %d frames total, mode=BLOCKING-SEQUENTIAL",
            self._source, self.width, self.height, self.fps, self.total_frames,
        )
        return True

    def read(self, timeout: float = 5.0) -> Optional[TimestampedFrame]:
        """
        Read the next frame synchronously (blocking).

        The timeout parameter is ignored (kept for API compatibility).
        Returns None when the video ends.
        """
        if self._cap is None or not self._running:
            return None

        ret, frame = self._cap.read()

        if not ret:
            if self._loop_video:
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                self._frame_index = 0
                ret, frame = self._cap.read()
                if not ret:
                    self._running = False
                    return None
            else:
                logger.info("[SEQ-READER] End of video reached at frame %d", self._frame_index)
                self._running = False
                return None

        self._frame_index += 1
        self._total_read += 1
        self._total_consumed += 1
        if self._srt_source is not None and self._srt_source.entries:
            t0 = self._srt_source.entries[0].start_ms
            ts_ms = int(t0 + (self._frame_index - 1) * (1000.0 / self.fps))
        else:
            ts_ms = int(self._cap.get(cv2.CAP_PROP_POS_MSEC))

        return TimestampedFrame(
            frame=frame,
            frame_index=self._frame_index,
            timestamp_ms=ts_ms,
            captured_at=time.monotonic(),
        )

    def read_with_timestamp(self) -> tuple[bool, Optional[np.ndarray], int]:
        tsf = self.read()
        if tsf is None:
            return False, None, 0
        return True, tsf.frame, int(tsf.timestamp_ms)

    def stop(self) -> None:
        """Release the video capture resource."""
        self._running = False
        if self._cap is not None:
            self._cap.release()
        logger.info(
            "[SEQ-READER] Stopped. read=%d dropped=%d consumed=%d",
            self._total_read, self._total_dropped, self._total_consumed,
        )

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def dropped_count(self) -> int:
        return 0  # Sequential reader never drops frames

    @property
    def _queue(self):
        """Compatibility shim: empty queue-like object for loop termination checks."""
        class _FakeQueue:
            @staticmethod
            def empty():
                return True
        return _FakeQueue()

