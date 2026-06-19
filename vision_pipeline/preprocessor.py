"""
vision_pipeline/preprocessor.py — Image Pre-Processing for Map Matching.

Applies:
  1. HSV masking to suppress water (low texture, blue) and dense vegetation.
  2. Morphological cleanup to remove small noise blobs.
  3. CLAHE contrast enhancement on the luminance channel.
  4. Optional GPU acceleration path (OpenCV CUDA) when USE_GPU=True.

All operations are stateless. Call preprocess(frame) → processed_frame.
"""

import logging
from typing import Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# HSV Mask Ranges
# ---------------------------------------------------------------------------

# Water: low saturation OR strong blue hue
_WATER_LOWER_BLUE = np.array([100, 40, 40], dtype=np.uint8)
_WATER_UPPER_BLUE = np.array([135, 255, 255], dtype=np.uint8)
_WATER_LOWER_DESAT = np.array([0, 0, 120], dtype=np.uint8)
_WATER_UPPER_DESAT = np.array([180, 30, 220], dtype=np.uint8)

# Dense uniform vegetation: strong green, high saturation
_VEG_LOWER = np.array([35, 60, 30], dtype=np.uint8)
_VEG_UPPER = np.array([85, 255, 180], dtype=np.uint8)


# ---------------------------------------------------------------------------
# CLAHE instance (created once)
# ---------------------------------------------------------------------------
_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def preprocess(
    frame: np.ndarray,
    use_gpu: bool = False,
    suppress_water: bool = True,
    suppress_vegetation: bool = True,
    target_size: Optional[tuple[int, int]] = None,
) -> np.ndarray:
    """
    Pre-process a raw camera frame for feature extraction.

    Steps:
        1. Immediately convert BGR/RGB input to 8-bit grayscale.
        2. Optionally resize to ``target_size`` (W, H).
        3. If masking is active, build the featureless mask from the original BGR.
        4. Apply the mask on the grayscale image by setting masked regions to 128.
        5. Apply CLAHE directly to the grayscale frame.

    Args:
        frame:               BGR/RGB uint8 input image.
        use_gpu:             If True, attempt CUDA-accelerated morphology.
        suppress_water:      Mask and neutralize water-like regions.
        suppress_vegetation: Mask and neutralize dense vegetation regions.
        target_size:         Optional (W, H) to resize before processing.

    Returns:
        Preprocessed 8-bit grayscale uint8 image of the same or ``target_size`` dimensions.
    """
    if frame is None or frame.size == 0:
        logger.warning("preprocessor: received empty frame — returning as-is.")
        return frame

    # --- 1. Immediately convert to grayscale to optimize CPU load ---
    if len(frame.shape) == 3:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    else:
        gray = frame.copy()

    # --- 2. Resize ---
    if target_size is not None:
        gray = cv2.resize(gray, target_size, interpolation=cv2.INTER_AREA)

    # --- 3. Build featureless mask (requires color information) ---
    if (suppress_water or suppress_vegetation) and len(frame.shape) == 3:
        color_img = frame
        if target_size is not None:
            color_img = cv2.resize(frame, target_size, interpolation=cv2.INTER_AREA)
        
        mask = _build_featureless_mask(color_img, suppress_water, suppress_vegetation)

        if mask is not None:
            # Morphological cleanup
            mask = _morphological_cleanup(mask, use_gpu=use_gpu)
            # Apply: set masked regions to neutral grey (128) in the grayscale image
            gray[mask > 0] = 128

    # --- 4. CLAHE directly on the grayscale frame ---
    gray_enhanced = _CLAHE.apply(gray)

    return gray_enhanced


# ---------------------------------------------------------------------------
# Internal Helpers
# ---------------------------------------------------------------------------

def _build_featureless_mask(
    bgr: np.ndarray,
    suppress_water: bool,
    suppress_vegetation: bool,
) -> Optional[np.ndarray]:
    """
    Build a binary mask (255=featureless) combining water and vegetation masks.

    Args:
        bgr:                 BGR image.
        suppress_water:      Include water mask.
        suppress_vegetation: Include vegetation mask.

    Returns:
        uint8 mask (H, W) or None if no suppression requested.
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    combined_mask = np.zeros(bgr.shape[:2], dtype=np.uint8)
    any_active = False

    if suppress_water:
        water_blue = cv2.inRange(hsv, _WATER_LOWER_BLUE, _WATER_UPPER_BLUE)
        water_desat = cv2.inRange(hsv, _WATER_LOWER_DESAT, _WATER_UPPER_DESAT)
        combined_mask |= water_blue
        combined_mask |= water_desat
        any_active = True

    if suppress_vegetation:
        veg_mask = cv2.inRange(hsv, _VEG_LOWER, _VEG_UPPER)
        combined_mask |= veg_mask
        any_active = True

    if not any_active:
        return None

    # Suppress mask if it covers too much of the frame (>80%) — image may be
    # a homogeneous sky shot or sensor error; do not mask in that case.
    coverage = np.count_nonzero(combined_mask) / combined_mask.size
    if coverage > 0.80:
        logger.debug(
            "preprocessor: mask coverage %.0f%% > 80%% — skipping suppression.",
            coverage * 100,
        )
        return None

    return combined_mask


def _morphological_cleanup(
    mask: np.ndarray,
    kernel_size: int = 7,
    use_gpu: bool = False,
) -> np.ndarray:
    """
    Apply morphological opening + dilation to clean the featureless mask.

    Args:
        mask:        Binary mask (0/255).
        kernel_size: Structuring element size.
        use_gpu:     Attempt CUDA morphology if True.

    Returns:
        Cleaned binary mask.
    """
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)
    )

    if use_gpu:
        try:
            gpu_mask = cv2.cuda_GpuMat()
            gpu_mask.upload(mask)
            # OpenCV CUDA morphology
            morph_filter = cv2.cuda.createMorphologyFilter(
                cv2.MORPH_OPEN, cv2.CV_8UC1, kernel, iterations=1
            )
            gpu_opened = morph_filter.apply(gpu_mask)
            morph_filter2 = cv2.cuda.createMorphologyFilter(
                cv2.MORPH_DILATE, cv2.CV_8UC1, kernel, iterations=1
            )
            gpu_dilated = morph_filter2.apply(gpu_opened)
            return gpu_dilated.download()
        except (cv2.error, AttributeError) as exc:
            logger.debug("GPU morphology failed (%s) — falling back to CPU.", exc)

    # CPU path
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    dilated = cv2.dilate(opened, kernel, iterations=1)
    return dilated
