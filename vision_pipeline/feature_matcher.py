"""
vision_pipeline/feature_matcher.py — Feature Extraction and Matching.

Primary backend: SuperPoint + SuperGlue (if torch + lightglue installed).
CPU fallback:    AKAZE + BFMatcher (always available with OpenCV).

Key optimisation: tile keypoints are pre-computed once at startup and cached
in the PklTileStore, so no tile re-extraction occurs during the flight loop.
"""

import logging
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from map_database.pkl_store import PklTileStore

logger = logging.getLogger(__name__)

# Type alias: keypoints + descriptors pair
KpDesc = Tuple[List[cv2.KeyPoint], Optional[np.ndarray]]


# ---------------------------------------------------------------------------
# AKAZE Singleton (created once)
# ---------------------------------------------------------------------------
_akaze = cv2.AKAZE_create(
    descriptor_type=cv2.AKAZE_DESCRIPTOR_MLDB,
    descriptor_size=0,
    descriptor_channels=3,
    threshold=0.0002,  # Lowered to 0.0002 to detect 100+ keypoints on 256x256 satellite tiles
    nOctaves=4,
    nOctaveLayers=4,
    diffusivity=cv2.KAZE_DIFF_PM_G2,
)

_bf_matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)


# ---------------------------------------------------------------------------
# SuperPoint / SuperGlue (optional)
# ---------------------------------------------------------------------------

def _try_import_superglue() -> bool:
    """Return True if SuperPoint/LightGlue can be imported."""
    try:
        import torch  # noqa: F401
        from lightglue import LightGlue, SuperPoint  # noqa: F401
        return True
    except ImportError:
        return False


_SUPERGLUE_AVAILABLE: bool = _try_import_superglue()


# ---------------------------------------------------------------------------
# FeatureMatcher
# ---------------------------------------------------------------------------

class FeatureMatcher:
    """
    Extracts keypoints + descriptors and matches a query frame to a tile image.

    Calling precompute_tile_keypoints() at startup caches descriptors for
    every tile in the PklTileStore, eliminating repeated extraction overhead.

    Args:
        store:      PklTileStore instance.
        zoom:       Zoom level.
        use_gpu:    Use CUDA SuperPoint if available.
        backend:    "auto" (SuperGlue if available, else AKAZE), "akaze", or "superglue".
    """

    def __init__(
        self,
        store: PklTileStore,
        zoom: int,
        use_gpu: bool = False,
        backend: str = "auto",
    ) -> None:
        self._store = store
        self._zoom = zoom
        self._use_gpu = use_gpu

        if backend == "auto":
            self._use_superglue = _SUPERGLUE_AVAILABLE
        elif backend == "superglue":
            self._use_superglue = _SUPERGLUE_AVAILABLE
            if not _SUPERGLUE_AVAILABLE:
                logger.warning(
                    "SuperGlue requested but not available — falling back to AKAZE."
                )
        else:
            self._use_superglue = False

        logger.info(
            "FeatureMatcher initialised: backend=%s, GPU=%s",
            "SuperGlue" if self._use_superglue else "AKAZE",
            use_gpu,
        )

        # SuperPoint extractor (lazy init)
        self._sp_extractor = None
        self._lg_matcher = None
        if self._use_superglue:
            self._init_superglue()

    # ------------------------------------------------------------------
    # Startup pre-computation
    # ------------------------------------------------------------------

    def precompute_tile_keypoints(self) -> int:
        """
        Pre-compute AKAZE keypoints for every tile in the store and cache them.

        This is called once at startup. After this, tile descriptor extraction
        is skipped during the flight loop for AKAZE-mode matching.

        Returns:
            Number of tiles processed.
        """
        if self._use_superglue:
            logger.info(
                "SuperGlue mode: skipping AKAZE pre-computation "
                "(SuperPoint is query-time only)."
            )
            return 0

        keys = self._store.all_keys()
        logger.info(
            "Pre-computing AKAZE keypoints for %d tiles…", len(keys)
        )
        processed = 0
        for zoom, tx, ty in keys:
            tile_img = self._store.get_tile(zoom, tx, ty)
            if tile_img is None:
                continue
            gray = cv2.cvtColor(tile_img, cv2.COLOR_BGR2GRAY)
            kp, desc = _akaze.detectAndCompute(gray, None)
            self._store.store_keypoints(zoom, tx, ty, kp, desc, key_prefix="akaze")
            processed += 1
            if processed % 500 == 0:
                logger.info("  … %d / %d tiles pre-computed", processed, len(keys))

        logger.info("Pre-computation complete: %d tiles.", processed)
        return processed

    # ------------------------------------------------------------------
    # Matching API
    # ------------------------------------------------------------------

    def match(
        self,
        query_img: np.ndarray,
        tile_x: int,
        tile_y: int,
    ) -> Tuple[List[cv2.DMatch], KpDesc, KpDesc]:
        """
        Match a query image against a specific tile.

        Args:
            query_img: Preprocessed BGR query frame.
            tile_x:    Tile column index.
            tile_y:    Tile row index.

        Returns:
            (good_matches, (kp_query, desc_query), (kp_tile, desc_tile))
            Returns empty lists/None if matching fails.
        """
        tile_data = self._store.get_tile_data(self._zoom, tile_x, tile_y)
        if tile_data is None:
            logger.debug("match: tile (%d,%d) not in store.", tile_x, tile_y)
            return [], ([], None), ([], None)

        tile_img: np.ndarray = tile_data["image"]

        if self._use_superglue:
            return self._match_superglue(query_img, tile_img)
        else:
            return self._match_akaze(query_img, tile_img, tile_data)

    def quick_confidence(
        self,
        query_img: np.ndarray,
        tile_img: np.ndarray,
    ) -> float:
        """
        Fast confidence estimate for use in DynamicSearch.match_fn.

        Uses AKAZE regardless of configured backend (speed priority).

        Args:
            query_img: Preprocessed BGR query frame.
            tile_img:  Tile BGR image from store.

        Returns:
            Estimated confidence in [0.0, 1.0].
        """
        try:
            gray_q = cv2.cvtColor(query_img, cv2.COLOR_BGR2GRAY)
            gray_t = cv2.cvtColor(tile_img, cv2.COLOR_BGR2GRAY)
            kp_q, desc_q = _akaze.detectAndCompute(gray_q, None)
            kp_t, desc_t = _akaze.detectAndCompute(gray_t, None)
            if desc_q is None or desc_t is None or len(kp_q) < 4 or len(kp_t) < 4:
                return 0.0
            matches = _bf_matcher.knnMatch(desc_q, desc_t, k=2)
            good = _lowe_ratio_filter(matches, ratio=0.75)
            return min(1.0, len(good) / max(len(kp_q), 1))
        except cv2.error as exc:
            logger.debug("quick_confidence error: %s", exc)
            return 0.0

    # ------------------------------------------------------------------
    # AKAZE backend
    # ------------------------------------------------------------------

    def _match_akaze(
        self,
        query_img: np.ndarray,
        tile_img: np.ndarray,
        tile_data: Dict,
    ) -> Tuple[List[cv2.DMatch], KpDesc, KpDesc]:
        gray_q = cv2.cvtColor(query_img, cv2.COLOR_BGR2GRAY)
        kp_q, desc_q = _akaze.detectAndCompute(gray_q, None)

        if desc_q is None or len(kp_q) < 4:
            return [], (kp_q, desc_q), ([], None)

        # Use pre-computed tile keypoints if available
        kp_t = tile_data.get("kp_akaze") or []
        desc_t = tile_data.get("desc_akaze")

        if desc_t is None or len(kp_t) < 4:
            gray_t = cv2.cvtColor(tile_img, cv2.COLOR_BGR2GRAY)
            kp_t, desc_t = _akaze.detectAndCompute(gray_t, None)

        if desc_t is None or len(kp_t) < 4:
            return [], (kp_q, desc_q), (kp_t, desc_t)

        raw_matches = _bf_matcher.knnMatch(desc_q, desc_t, k=2)
        good_matches = _lowe_ratio_filter(raw_matches, ratio=0.75)

        logger.debug(
            "AKAZE: kp_q=%d kp_t=%d raw=%d good=%d",
            len(kp_q), len(kp_t), len(raw_matches), len(good_matches),
        )

        return good_matches, (kp_q, desc_q), (kp_t, desc_t)

    # ------------------------------------------------------------------
    # SuperGlue backend
    # ------------------------------------------------------------------

    def _init_superglue(self) -> None:
        """Lazily initialise SuperPoint + LightGlue."""
        try:
            import torch
            from lightglue import LightGlue, SuperPoint

            device = "cuda" if (self._use_gpu and torch.cuda.is_available()) else "cpu"
            self._sp_extractor = SuperPoint(max_num_keypoints=512).eval().to(device)
            self._lg_matcher = LightGlue(features="superpoint").eval().to(device)
            self._torch_device = device
            logger.info("SuperPoint + LightGlue initialised on device: %s", device)
        except Exception as exc:
            logger.warning("SuperGlue init failed (%s) — falling back to AKAZE.", exc)
            self._use_superglue = False

    def _match_superglue(
        self,
        query_img: np.ndarray,
        tile_img: np.ndarray,
    ) -> Tuple[List[cv2.DMatch], KpDesc, KpDesc]:
        """Match using SuperPoint + LightGlue."""
        try:
            import torch
            from lightglue.utils import numpy_image_to_torch, rbd

            def _to_tensor(bgr: np.ndarray):
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                return numpy_image_to_torch(rgb).to(self._torch_device)

            with torch.inference_mode():
                feat_q = self._sp_extractor.extract(_to_tensor(query_img))
                feat_t = self._sp_extractor.extract(_to_tensor(tile_img))
                matches_data = self._lg_matcher({"image0": feat_q, "image1": feat_t})
                feat_q, feat_t, matches_data = rbd(feat_q), rbd(feat_t), rbd(matches_data)

            idx = matches_data["matches"]
            valid = idx[:, 0] >= 0

            kp_q_np = feat_q["keypoints"].cpu().numpy()
            kp_t_np = feat_t["keypoints"].cpu().numpy()
            match_idx = idx[valid].cpu().numpy()

            kp_q = [cv2.KeyPoint(float(p[0]), float(p[1]), 1.0) for p in kp_q_np]
            kp_t = [cv2.KeyPoint(float(p[0]), float(p[1]), 1.0) for p in kp_t_np]
            good_matches = [
                cv2.DMatch(int(m[0]), int(m[1]), 0.0) for m in match_idx
            ]

            logger.debug(
                "SuperGlue: kp_q=%d kp_t=%d matches=%d",
                len(kp_q), len(kp_t), len(good_matches),
            )

            return good_matches, (kp_q, None), (kp_t, None)

        except Exception as exc:
            logger.warning("SuperGlue match failed (%s) — falling back to AKAZE.", exc)
            self._use_superglue = False
            # Recurse into AKAZE path
            tile_data = {"kp_akaze": None, "desc_akaze": None}
            return self._match_akaze(query_img, tile_img, tile_data)


# ---------------------------------------------------------------------------
# Lowe's ratio test helper
# ---------------------------------------------------------------------------

def _lowe_ratio_filter(
    matches: List[List[cv2.DMatch]],
    ratio: float = 0.75,
) -> List[cv2.DMatch]:
    """
    Apply Lowe's ratio test to filter ambiguous matches.

    Args:
        matches: knnMatch output (k=2 pairs).
        ratio:   Acceptance ratio threshold.

    Returns:
        List of good DMatch objects.
    """
    good: List[cv2.DMatch] = []
    for pair in matches:
        if len(pair) == 2:
            m, n = pair
            if m.distance < ratio * n.distance:
                good.append(m)
    return good
