"""
utils/logger.py — Centralized Logging Configuration.

Call setup_logging() once at the start of main.py.
All other modules retrieve loggers with logging.getLogger(__name__).
"""

import logging
import logging.handlers
import os
import sys
from typing import Optional


def setup_logging(
    level: str = "INFO",
    log_file: Optional[str] = None,
    max_bytes: int = 10 * 1024 * 1024,   # 10 MB
    backup_count: int = 3,
) -> None:
    """
    Configure the root logger with console + optional rotating file handler.

    Args:
        level:        Log level name ("DEBUG", "INFO", "WARNING", "ERROR").
        log_file:     Optional path for a rotating log file. None = console only.
        max_bytes:    Maximum log file size before rotation.
        backup_count: Number of backup log files to keep.
    """
    numeric_level = getattr(logging, level.upper(), logging.INFO)

    fmt = logging.Formatter(
        fmt="%(asctime)s.%(msecs)03d [%(levelname)-8s] %(name)-30s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    root = logging.getLogger()
    root.setLevel(numeric_level)
    root.handlers.clear()

    # --- Console handler ---
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(fmt)
    console.setLevel(numeric_level)
    root.addHandler(console)

    # --- File handler (optional) ---
    if log_file:
        os.makedirs(os.path.dirname(os.path.abspath(log_file)) or ".", exist_ok=True)
        file_handler = logging.handlers.RotatingFileHandler(
            log_file,
            maxBytes=max_bytes,
            backupCount=backup_count,
            encoding="utf-8",
        )
        file_handler.setFormatter(fmt)
        file_handler.setLevel(numeric_level)
        root.addHandler(file_handler)

    # Silence noisy third-party loggers
    for noisy in ("pymavlink", "libusb", "picamera2"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
