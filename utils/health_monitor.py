"""
utils/health_monitor.py — Runtime Health and Performance Monitor.

Tracks match rates, loop timing, confidence statistics, and consecutive
failure counts. Exposes a get_report() dict for logging and telemetry.
"""

import logging
import threading
import time
from collections import deque
from typing import Deque, Dict, Optional

logger = logging.getLogger(__name__)


class HealthMonitor:
    """
    Thread-safe monitor for the vision pipeline loop.

    Attributes tracked
    ------------------
    - Loop iteration timing (ms)
    - Vision match success / failure counts
    - Consecutive failure streak
    - NMEA injection success rate
    - Confidence values (rolling window)
    """

    def __init__(self, window: int = 100) -> None:
        """
        Args:
            window: Rolling window size for rate calculations.
        """
        self._lock = threading.Lock()
        self._window = window

        # Counters
        self._total_frames: int = 0
        self._successful_matches: int = 0
        self._failed_matches: int = 0
        self._consecutive_failures: int = 0
        self._max_consecutive_failures: int = 0
        self._nmea_sent: int = 0
        self._nmea_errors: int = 0

        # Rolling buffers
        self._loop_times_ms: Deque[float] = deque(maxlen=window)
        self._confidences: Deque[float] = deque(maxlen=window)

        # Timestamps
        self._start_time: float = time.monotonic()
        self._last_frame_time: Optional[float] = None

    # ------------------------------------------------------------------
    # Event recording
    # ------------------------------------------------------------------

    def record_loop_time(self, elapsed_ms: float) -> None:
        """Record the wall-clock duration of one main loop iteration."""
        with self._lock:
            self._loop_times_ms.append(elapsed_ms)

    def record_match_success(self, confidence: float) -> None:
        """Record a successful vision match with its confidence score."""
        with self._lock:
            self._total_frames += 1
            self._successful_matches += 1
            self._consecutive_failures = 0
            self._confidences.append(confidence)
            self._last_frame_time = time.monotonic()

    def record_match_failure(self) -> None:
        """Record a failed match attempt (below confidence threshold)."""
        with self._lock:
            self._total_frames += 1
            self._failed_matches += 1
            self._consecutive_failures += 1
            if self._consecutive_failures > self._max_consecutive_failures:
                self._max_consecutive_failures = self._consecutive_failures
            self._last_frame_time = time.monotonic()

    def record_nmea_sent(self) -> None:
        """Record a successful NMEA sentence injection."""
        with self._lock:
            self._nmea_sent += 1

    def record_nmea_error(self) -> None:
        """Record an NMEA serial write failure."""
        with self._lock:
            self._nmea_errors += 1

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    @property
    def consecutive_failures(self) -> int:
        """Current consecutive failure count (reset on any success)."""
        with self._lock:
            return self._consecutive_failures

    @property
    def match_rate(self) -> float:
        """Rolling match success rate [0.0–1.0] over the last window frames."""
        with self._lock:
            total = len(self._loop_times_ms)
            if total == 0:
                return 0.0
            ok = sum(
                1 for c in self._confidences if c > 0
            )
            return ok / total

    def get_report(self) -> Dict:
        """
        Return a snapshot dict suitable for logging or telemetry.

        Returns:
            Dict with performance and health statistics.
        """
        with self._lock:
            elapsed_s = time.monotonic() - self._start_time
            loop_times = list(self._loop_times_ms)
            confs = list(self._confidences)

            avg_loop_ms = sum(loop_times) / len(loop_times) if loop_times else 0.0
            max_loop_ms = max(loop_times) if loop_times else 0.0
            avg_conf = sum(confs) / len(confs) if confs else 0.0
            success_rate = (
                self._successful_matches / max(self._total_frames, 1) * 100
            )

            return {
                "uptime_s": round(elapsed_s, 1),
                "total_frames": self._total_frames,
                "successful_matches": self._successful_matches,
                "failed_matches": self._failed_matches,
                "success_rate_pct": round(success_rate, 1),
                "consecutive_failures": self._consecutive_failures,
                "max_consecutive_failures": self._max_consecutive_failures,
                "avg_loop_ms": round(avg_loop_ms, 1),
                "max_loop_ms": round(max_loop_ms, 1),
                "avg_confidence": round(avg_conf, 3),
                "nmea_sent": self._nmea_sent,
                "nmea_errors": self._nmea_errors,
            }

    def log_report(self) -> None:
        """Log a formatted health report at INFO level."""
        r = self.get_report()
        logger.info(
            "HEALTH | uptime=%.0fs frames=%d ok=%d fail=%d(consec=%d) "
            "rate=%.1f%% conf=%.3f loop_avg=%.1fms loop_max=%.1fms "
            "nmea=%d(err=%d)",
            r["uptime_s"],
            r["total_frames"],
            r["successful_matches"],
            r["failed_matches"],
            r["consecutive_failures"],
            r["success_rate_pct"],
            r["avg_confidence"],
            r["avg_loop_ms"],
            r["max_loop_ms"],
            r["nmea_sent"],
            r["nmea_errors"],
        )

    def check_alerts(self, max_consec: int = 20) -> None:
        """
        Check for degraded conditions and emit WARNING logs.

        Args:
            max_consec: Threshold for consecutive failures before alerting.
        """
        with self._lock:
            if self._consecutive_failures >= max_consec:
                logger.warning(
                    "HEALTH ALERT: %d consecutive match failures! "
                    "Check camera, PKL coverage, and altitude.",
                    self._consecutive_failures,
                )
            loop_times = list(self._loop_times_ms)
        if loop_times:
            max_ms = max(loop_times)
            if max_ms > 200.0:
                logger.warning(
                    "HEALTH ALERT: Loop max time %.1f ms exceeds 200 ms budget.",
                    max_ms,
                )
