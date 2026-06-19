"""
vision_pipeline/tile_loader.py — High-Performance .mbtiles I/O Layer.

Applies optimized SQLite configuration (WAL mode, memory temp_store, and
256MB memory-mapped page file mapping) to enable thousands of reads/sec
without saturating disk I/O on NVMe/SBC storage.
"""

import collections
import logging
import sqlite3
import threading
from typing import Generator, Optional, Tuple

import cv2
import numpy as np

# REQUIRES: pip install numpy opencv-python
logger = logging.getLogger(__name__)


# ── SQLITE CONNECTION FACTORY ────────────────────────────────────────────────

def get_mbtiles_connection(db_path: str) -> sqlite3.Connection:
    """
    Creates a new SQLite connection with speed-optimized PRAGMA settings.
    Enforces process-safety by creating a new connection instance on every call.
    """
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    
    # Apply WAL journaling and memory-optimized configurations
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA synchronous = NORMAL;")
    conn.execute("PRAGMA mmap_size = 268435456;")    # 256MB memory-mapped files
    conn.execute("PRAGMA cache_size = -65536;")      # 64MB page cache
    conn.execute("PRAGMA temp_store = MEMORY;")
    conn.execute("PRAGMA page_size = 4096;")          # Align with NVMe page size
    
    return conn


# ── CLASS-BASED LRU CACHE ────────────────────────────────────────────────────

class ProcessTileCache:
    """Process-local thread-safe Least Recently Used (LRU) Cache."""
    def __init__(self, max_tiles: int = 512) -> None:
        self.max_tiles = max_tiles
        self.cache = collections.OrderedDict()
        self.lock = threading.Lock()

    def get(self, key: Tuple[str, int, int, int]) -> Optional[np.ndarray]:
        """Fetch item from cache and move it to the end (most recently used)."""
        with self.lock:
            if key in self.cache:
                val = self.cache.pop(key)
                self.cache[key] = val
                return val
            return None

    def put(self, key: Tuple[str, int, int, int], val: np.ndarray) -> None:
        """Insert item to cache and evict least recently used items if capacity is exceeded."""
        with self.lock:
            if key in self.cache:
                self.cache.pop(key)
            self.cache[key] = val
            if len(self.cache) > self.max_tiles:
                self.cache.popitem(last=False)

    def clear(self) -> None:
        with self.lock:
            self.cache.clear()


# Create process-local cache instance
_tile_cache = ProcessTileCache(max_tiles=512)


# ── TILE FETCH FUNCTION ──────────────────────────────────────────────────────

# Thread-local storage to hold SQLite connection instances per thread
_thread_local = threading.local()

def _get_thread_connection(db_path: str) -> sqlite3.Connection:
    """Returns a thread-local SQLite connection to allow thread-safe access."""
    if not hasattr(_thread_local, "connections"):
        _thread_local.connections = {}
    if db_path not in _thread_local.connections:
        _thread_local.connections[db_path] = get_mbtiles_connection(db_path)
    return _thread_local.connections[db_path]


def fetch_tile(db_path: str, zoom: int, x: int, y: int) -> Optional[np.ndarray]:
    """
    Fetch and decode a tile image (BGR numpy array) from an MBTiles database.
    Checks the local LRU cache first, falling back to SQL reads on cache miss.
    """
    cache_key = (db_path, zoom, x, y)
    cached = _tile_cache.get(cache_key)
    if cached is not None:
        return cached

    # Apply TMS Y-flip mapping to match offline Web Mercator conventions
    tms_y = (2**zoom - 1) - y

    try:
        conn = _get_thread_connection(db_path)
        cursor = conn.cursor()
        cursor.execute(
            "SELECT tile_data FROM tiles WHERE zoom_level=? AND tile_column=? AND tile_row=?",
            (zoom, x, tms_y)
        )
        row = cursor.fetchone()
        
        if row is None:
            return None

        # Decode raw blob bytes directly to OpenCV BGR representation
        tile_data = row["tile_data"]
        nparr = np.frombuffer(tile_data, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is not None:
            _tile_cache.put(cache_key, img)
            
        return img

    except Exception as e:
        logger.error("Error reading tile (%d, %d) from %s: %s", x, y, db_path, e)
        return None


# ── SPIRAL SEARCH COORDINATE GENERATOR ────────────────────────────────────────

def spiral_tile_coords(cx: int, cy: int, max_radius: int) -> Generator[Tuple[int, int], None, None]:
    """
    Yields (x, y) tile coordinates starting from center (cx, cy)
    and expanding outwards in concentric rings.
    """
    yield cx, cy
    for r in range(1, max_radius + 1):
        # 1. Top edge (left-to-right)
        for x in range(cx - r, cx + r + 1):
            yield x, cy - r
        # 2. Right edge (top-to-bottom)
        for y in range(cy - r + 1, cy + r + 1):
            yield cx + r, y
        # 3. Bottom edge (right-to-left)
        for x in range(cx + r - 1, cx - r - 1, -1):
            yield x, cy + r
        # 4. Left edge (bottom-to-top)
        for y in range(cy + r - 1, cy - r, -1):
            yield cx - r, y
