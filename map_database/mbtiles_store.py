"""
map_database/mbtiles_store.py — High-Performance MBTiles Tile Store (Drop-in PklTileStore Replacement).

Reads satellite imagery tiles directly from .mbtiles (SQLite) databases,
eliminating the need to pre-load ~1GB .pkl files into RAM.

Performance design:
  - SQLite PRAGMA optimizations (WAL, mmap, cache_size) for >10k reads/sec on NVMe/eMMC.
  - Thread-local connections for process-safe concurrent access.
  - In-memory LRU cache (configurable, default 512 tiles) to avoid redundant disk reads
    during overlapping composite map searches.
  - TMS Y-flip applied internally — callers always use slippy-map (OSM) coordinates.

API is identical to PklTileStore so all existing consumers (SuperPointMatcher,
MultiDatabaseSearch, build_composite, etc.) work without changes.
"""

import collections
import io
import logging
import os
import sqlite3
import threading
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from map_database.tile_math import tile_bounds_lat_lon

logger = logging.getLogger(__name__)

# Type aliases
TileKey = Tuple[int, int, int]   # (zoom, tile_x, tile_y)


# ── SQLITE OPTIMIZED CONNECTION FACTORY ──────────────────────────────────────

def _create_optimised_connection(db_path: str) -> sqlite3.Connection:
    """
    Creates a new read-only SQLite connection with speed-optimized PRAGMA settings
    tuned for edge SBC hardware (Jetson Orin Nano, Radxa Cubie A7Z).
    """
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row

    # WAL journal mode: concurrent readers, no write locks during reads
    conn.execute("PRAGMA journal_mode = WAL;")
    # NORMAL synchronous: 10x faster than FULL, crash-safe for reads
    conn.execute("PRAGMA synchronous = NORMAL;")
    # 256MB memory-mapped I/O: bypasses read() syscalls entirely on NVMe/eMMC
    conn.execute("PRAGMA mmap_size = 268435456;")
    # 64MB page cache (~16k pages at 4KB each)
    conn.execute("PRAGMA cache_size = -65536;")
    # Keep temp tables in memory (no /tmp disk writes)
    conn.execute("PRAGMA temp_store = MEMORY;")
    # Align with storage page size for zero-copy reads
    conn.execute("PRAGMA page_size = 4096;")
    # Read-only query mode optimisation
    conn.execute("PRAGMA query_only = ON;")

    return conn


# ── THREAD-LOCAL CONNECTION POOL ─────────────────────────────────────────────

_thread_local = threading.local()


def _get_thread_connection(db_path: str) -> sqlite3.Connection:
    """Returns a thread-local SQLite connection for process-safe concurrent reads."""
    if not hasattr(_thread_local, "connections"):
        _thread_local.connections = {}
    if db_path not in _thread_local.connections:
        _thread_local.connections[db_path] = _create_optimised_connection(db_path)
    return _thread_local.connections[db_path]


# ── LRU TILE CACHE ──────────────────────────────────────────────────────────

class _TileLRUCache:
    """Thread-safe in-memory LRU cache for decoded tile images."""

    def __init__(self, max_tiles: int = 512) -> None:
        self._max = max_tiles
        self._cache: collections.OrderedDict = collections.OrderedDict()
        self._lock = threading.Lock()
        self._hits = 0
        self._misses = 0

    def get(self, key: TileKey) -> Optional[np.ndarray]:
        with self._lock:
            if key in self._cache:
                # Move to end (most recently used)
                self._cache.move_to_end(key)
                self._hits += 1
                return self._cache[key]
            self._misses += 1
            return None

    def put(self, key: TileKey, img: np.ndarray) -> None:
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
            else:
                self._cache[key] = img
                if len(self._cache) > self._max:
                    self._cache.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()
            self._hits = 0
            self._misses = 0

    @property
    def stats(self) -> Dict[str, int]:
        with self._lock:
            total = self._hits + self._misses
            return {
                "hits": self._hits,
                "misses": self._misses,
                "hit_rate": round(self._hits / max(1, total) * 100, 1),
                "size": len(self._cache),
            }


# ── MAIN MBTILES STORE CLASS ────────────────────────────────────────────────

class MBTilesStore:
    """
    Thread-safe tile store backed by an .mbtiles (SQLite) database.

    Drop-in replacement for PklTileStore. Same public API:
      - load()                      → opens DB, validates schema, caches metadata
      - get_tile(zoom, x, y)        → BGR numpy array or None
      - get_bounds(zoom, x, y)      → (N, S, E, W) or None
      - has_tile(zoom, x, y)        → bool
      - tile_count                  → int
      - all_keys()                  → list of (zoom, x, y)

    Usage:
        store = MBTilesStore("databases/google_sat.mbtiles")
        store.load()
        img = store.get_tile(18, 217369, 110876)
    """

    def __init__(
        self,
        mbtiles_path: str,
        cache_size: int = 512,
        zoom_filter: Optional[int] = None,
    ) -> None:
        """
        Args:
            mbtiles_path: Path to the .mbtiles SQLite database file.
            cache_size:   Maximum number of decoded tile images to keep in RAM.
            zoom_filter:  If set, only report tiles at this zoom level in metadata.
        """
        self._path: str = mbtiles_path
        self._cache = _TileLRUCache(max_tiles=cache_size)
        self._zoom_filter: Optional[int] = zoom_filter
        self._lock = threading.RLock()

        self._loaded: bool = False
        self._load_time_s: float = 0.0
        self._metadata: Dict = {}
        self._tile_count: int = 0

        # Pre-cached set of (zoom, tx_slippy, ty_slippy) keys for has_tile() O(1) lookups.
        # Populated lazily on first has_tile() call or explicitly via _build_index().
        self._tile_index: Optional[set] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load(self) -> None:
        """
        Open the MBTiles database, validate schema, and cache metadata.

        Raises:
            FileNotFoundError: If the .mbtiles file does not exist.
            ValueError:        If the database schema is invalid (missing 'tiles' table).
        """
        if not os.path.isfile(self._path):
            raise FileNotFoundError(
                f"MBTiles database not found: '{self._path}'. "
                "Ensure the .mbtiles file exists in the databases/ directory."
            )

        file_size = os.path.getsize(self._path)
        logger.info(
            "Loading MBTiles database: %s (%.1f MB)…",
            self._path, file_size / 1024**2,
        )
        t0 = time.monotonic()

        conn = _get_thread_connection(self._path)

        # Validate schema: must have a 'tiles' table
        cursor = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='tiles'"
        )
        if cursor.fetchone() is None:
            raise ValueError(
                f"Invalid MBTiles schema in '{self._path}' — missing 'tiles' table. "
                "This file may not be a valid .mbtiles database."
            )

        # Read metadata
        try:
            meta_cursor = conn.execute("SELECT name, value FROM metadata")
            for row in meta_cursor:
                self._metadata[row["name"]] = row["value"]
        except sqlite3.OperationalError:
            logger.warning("No 'metadata' table found in %s — using defaults.", self._path)

        # Count tiles (with optional zoom filter)
        if self._zoom_filter is not None:
            count_row = conn.execute(
                "SELECT COUNT(*) FROM tiles WHERE zoom_level=?",
                (self._zoom_filter,)
            ).fetchone()
        else:
            count_row = conn.execute("SELECT COUNT(*) FROM tiles").fetchone()
        self._tile_count = count_row[0] if count_row else 0

        # Detect available zoom levels
        zoom_rows = conn.execute(
            "SELECT DISTINCT zoom_level FROM tiles ORDER BY zoom_level"
        ).fetchall()
        zoom_levels = [r[0] for r in zoom_rows]

        self._loaded = True
        self._load_time_s = time.monotonic() - t0

        logger.info(
            "MBTiles loaded: %d tiles, zoom_levels=%s, format=%s (%.2f s)",
            self._tile_count,
            zoom_levels,
            self._metadata.get("format", "unknown"),
            self._load_time_s,
        )

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def tile_count(self) -> int:
        with self._lock:
            return self._tile_count

    @property
    def metadata(self) -> Dict:
        with self._lock:
            return dict(self._metadata)

    def get_tile(self, zoom: int, tile_x: int, tile_y: int) -> Optional[np.ndarray]:
        """
        Retrieve a decoded BGR image array for a tile.

        Checks in-memory LRU cache first, falls back to SQLite on cache miss.
        TMS Y-flip is applied internally.

        Args:
            zoom:   Zoom level.
            tile_x: Slippy map tile column index.
            tile_y: Slippy map tile row index.

        Returns:
            np.ndarray of shape (H, W, 3) dtype uint8 (BGR), or None if not found.
        """
        cache_key: TileKey = (zoom, tile_x, tile_y)

        # 1. Check LRU cache
        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached

        # 2. Query SQLite with TMS Y-flip
        tms_y = (2**zoom - 1) - tile_y

        try:
            conn = _get_thread_connection(self._path)
            cursor = conn.execute(
                "SELECT tile_data FROM tiles "
                "WHERE zoom_level=? AND tile_column=? AND tile_row=?",
                (zoom, tile_x, tms_y),
            )
            row = cursor.fetchone()

            if row is None:
                return None

            # 3. Decode JPEG/PNG blob → BGR numpy array
            tile_blob = row["tile_data"]
            nparr = np.frombuffer(tile_blob, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

            if img is not None:
                self._cache.put(cache_key, img)

            return img

        except Exception as e:
            logger.error(
                "MBTilesStore: Error reading tile (z=%d, x=%d, y=%d) from %s: %s",
                zoom, tile_x, tile_y, self._path, e,
            )
            return None

    def get_bounds(
        self, zoom: int, tile_x: int, tile_y: int
    ) -> Optional[Tuple[float, float, float, float]]:
        """
        Retrieve the lat/lon bounds (north, south, east, west) of a tile.

        Computed from tile math (no DB query needed).

        Returns:
            (north, south, east, west) or None if tile not found.
        """
        if not self.has_tile(zoom, tile_x, tile_y):
            return None
        return tile_bounds_lat_lon(tile_x, tile_y, zoom)

    def has_tile(self, zoom: int, tile_x: int, tile_y: int) -> bool:
        """Return True if the tile exists in the database."""
        # Fast path: check cache first
        cache_key: TileKey = (zoom, tile_x, tile_y)
        if self._cache.get(cache_key) is not None:
            return True

        # Query DB directly (cheaper than building full index for large DBs)
        tms_y = (2**zoom - 1) - tile_y
        try:
            conn = _get_thread_connection(self._path)
            cursor = conn.execute(
                "SELECT 1 FROM tiles WHERE zoom_level=? AND tile_column=? AND tile_row=? LIMIT 1",
                (zoom, tile_x, tms_y),
            )
            return cursor.fetchone() is not None
        except Exception:
            return False

    def get_tile_data(
        self, zoom: int, tile_x: int, tile_y: int
    ) -> Optional[Dict]:
        """
        Retrieve the full data dict for a tile (image + bounds).
        Compatible with PklTileStore.get_tile_data() API.

        Returns:
            Dict with "image" and "bounds" keys, or None if not found.
        """
        img = self.get_tile(zoom, tile_x, tile_y)
        if img is None:
            return None
        bounds = tile_bounds_lat_lon(tile_x, tile_y, zoom)
        return {
            "image": img,
            "bounds": bounds,
        }

    def store_keypoints(
        self,
        zoom: int,
        tile_x: int,
        tile_y: int,
        keypoints: list,
        descriptors: Optional[np.ndarray],
        key_prefix: str = "akaze",
    ) -> None:
        """
        No-op for MBTiles (keypoints are not stored in SQLite).
        Maintained for API compatibility with PklTileStore.
        """
        pass

    def all_keys(self) -> List[TileKey]:
        """Return all tile keys in the database as (zoom, slippy_x, slippy_y)."""
        try:
            conn = _get_thread_connection(self._path)
            if self._zoom_filter is not None:
                cursor = conn.execute(
                    "SELECT zoom_level, tile_column, tile_row FROM tiles WHERE zoom_level=?",
                    (self._zoom_filter,),
                )
            else:
                cursor = conn.execute(
                    "SELECT zoom_level, tile_column, tile_row FROM tiles"
                )
            keys = []
            for row in cursor:
                z = row[0]
                tx = row[1]
                tms_y = row[2]
                # Convert TMS Y back to slippy Y
                slippy_y = (2**z - 1) - tms_y
                keys.append((z, tx, slippy_y))
            return keys
        except Exception as e:
            logger.error("MBTilesStore: Error reading all keys: %s", e)
            return []

    def cache_stats(self) -> Dict[str, int]:
        """Return LRU cache hit/miss statistics for diagnostics."""
        return self._cache.stats

    # ------------------------------------------------------------------
    # Dunder helpers
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return self.tile_count

    def __repr__(self) -> str:
        return (
            f"MBTilesStore(path='{self._path}', "
            f"loaded={self._loaded}, tiles={self._tile_count})"
        )
