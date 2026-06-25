"""
vision_pipeline/superpoint_matcher.py — Accelerated SuperPoint + LightGlue Matcher.

Features:
- Phase A: Optional torch.compile() model speedup.
- Phase B: TensorRT (SuperPoint) and ONNX Runtime + TensorRT EP (LightGlue) acceleration.
- Built-in automatic ONNX export and engine compilation.
- Sub-pixel refinement on keypoints for precise visual positioning.
- Scoping fixes to prevent UnboundLocalErrors.
"""

import collections
import logging
import math
import os
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from lightglue.utils import numpy_image_to_torch

from map_database.tile_math import lat_lon_to_tile, pixel_to_lat_lon
from vision_pipeline.homography import compute_homography_with_refinement

# REQUIRES: pip install tensorrt onnxruntime-gpu
logger = logging.getLogger(__name__)

TILE_SIZE = 256
MIN_MATCH_ALTITUDE_M = 20.0


def _as_bgr(frame: np.ndarray) -> np.ndarray:
    """Accept grayscale or BGR; SuperPoint resize path expects 3-channel for colour ops."""
    if frame.ndim == 2:
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    return frame


def _rotate_tile_north_up(tile_gray: np.ndarray, heading_deg: float) -> np.ndarray:
    """Rotate map tile (not the live camera frame) to north-up alignment."""
    hdg = float(heading_deg) % 360.0
    if hdg == 0.0:
        return tile_gray
    h, w = tile_gray.shape[:2]
    center = (w / 2.0, h / 2.0)
    rot_mat = cv2.getRotationMatrix2D(center, hdg, 1.0)
    return cv2.warpAffine(
        tile_gray, rot_mat, (w, h),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=128,
    )

# ── ONNX WRAPPER FOR LIGHTGLUE ───────────────────────────────────────────────

class LightGlueONNXWrapper(torch.nn.Module):
    """Wraps LightGlue model to expose tensor inputs/outputs for ONNX export."""
    def __init__(self, matcher):
        super().__init__()
        self.matcher = matcher

    def forward(self, kpts0: torch.Tensor, desc0: torch.Tensor, kpts1: torch.Tensor, desc1: torch.Tensor):
        size0 = torch.tensor([[256.0, 256.0]], device=kpts0.device)
        size1 = torch.tensor([[256.0, 256.0]], device=kpts1.device)
        data = {
            "image0": {"keypoints": kpts0, "descriptors": desc0, "image_size": size0},
            "image1": {"keypoints": kpts1, "descriptors": desc1, "image_size": size1}
        }
        res = self.matcher(data)
        return res["matches0"], res["matching_scores0"]


# ── UNIFIED ACCELERATED INFERENCE CLASS ───────────────────────────────────────

class SuperPointLightGlueInference:
    """Unified engine to orchestrate PyTorch/torch.compile and TensorRT execution."""
    # Fixed dimensions for torch.compile stability — eliminates CUDAGraph recompilation
    FIXED_H = 512
    FIXED_W = 512

    def __init__(self, max_keypoints: int = 2048, use_trt: bool = False, use_compile: bool = True):
        self.max_keypoints = max_keypoints
        self.use_trt = use_trt
        self.use_compile = use_compile
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        if self.device == 'cpu':
            logger.critical("CUDA unavailable! JetPack environment is misconfigured.")
        
        self.sp_onnx = "superpoint.onnx"
        self.sp_engine = "superpoint.engine"
        self.lg_onnx = "lightglue.onnx"
        
        # Load and configure models
        if self.use_trt and torch.cuda.is_available():
            try:
                self._init_trt()
            except Exception as e:
                logger.error("Failed to initialize TensorRT: %s. Falling back to PyTorch.", e)
                self.use_trt = False
                self._init_pytorch()
        else:
            self._init_pytorch()

    def _init_pytorch(self):
        from lightglue import LightGlue, SuperPoint
        logger.info("Initializing native PyTorch SuperPoint and LightGlue models on %s...", self.device)
        self.superpoint = SuperPoint(max_num_keypoints=self.max_keypoints).eval().to(self.device)
        self.lightglue = LightGlue(
            features="superpoint",
            filter_threshold=0.2,
        ).eval().to(self.device)
        self.extractor = self.superpoint
        self.matcher = self.lightglue
        
        if self.use_compile:
            try:
                logger.info("Applying torch.compile() with mode='reduce-overhead'...")
                self.extractor = torch.compile(self.extractor, mode="reduce-overhead")
                self.matcher = torch.compile(self.matcher, mode="reduce-overhead")
            except Exception as e:
                logger.warning("torch.compile failed, falling back to standard PyTorch: %s", e)

    def _init_trt(self):
        import tensorrt as trt
        import onnxruntime as ort
        
        # 1. Prepare SuperPoint TRT Engine
        if not os.path.exists(self.sp_engine):
            logger.info("TensorRT SuperPoint engine not found. Exporting to ONNX...")
            self._export_superpoint_onnx()
            self._build_superpoint_engine()
            
        self.trt_logger = trt.Logger(trt.Logger.WARNING)
        with open(self.sp_engine, "rb") as f, trt.Runtime(self.trt_logger) as runtime:
            self.sp_engine_data = runtime.deserialize_cuda_engine(f.read())
            self.sp_context = self.sp_engine_data.create_execution_context()
            
        # 2. Prepare LightGlue ONNX Session with TensorRT EP
        if not os.path.exists(self.lg_onnx):
            logger.info("ONNX LightGlue model not found. Exporting...")
            self._export_lightglue_onnx()
            
        providers = [
            ('TensorRTExecutionProvider', {
                'device_id': 0,
                'trt_max_workspace_size': 2147483648,
                'trt_fp16_enable': True,
                'trt_engine_cache_enable': True,
                'trt_engine_cache_path': '/tmp/trt_cache',
            }),
            ('CUDAExecutionProvider', {
                'device_id': 0,
            })
        ]
        logger.info("Initializing ONNX Runtime for LightGlue with TensorRT EP...")
        self.lg_session = ort.InferenceSession(self.lg_onnx, providers=providers)

    def _export_superpoint_onnx(self):
        from lightglue import SuperPoint
        model = SuperPoint(max_num_keypoints=self.max_keypoints).eval().to(self.device)
        dummy_input = torch.randn(1, 1, 256, 256).to(self.device)
        torch.onnx.export(
            model,
            dummy_input,
            self.sp_onnx,
            input_names=["image"],
            output_names=["keypoints", "descriptors", "scores"],
            dynamic_axes={
                "image": {2: "height", 3: "width"},
                "keypoints": {1: "num_keypoints"},
                "descriptors": {1: "num_keypoints"},
                "scores": {1: "num_keypoints"},
            },
            opset_version=17
        )
        logger.info("Saved SuperPoint ONNX to %s", self.sp_onnx)

    def _build_superpoint_engine(self):
        import tensorrt as trt
        logger.info("Compiling TensorRT engine for SuperPoint (FP16)...")
        builder = trt.Builder(self.trt_logger)
        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30) # 1GB
        
        if builder.platform_has_fast_fp16:
            config.set_flag(trt.BuilderFlag.FP16)
            
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
        parser = trt.OnnxParser(network, self.trt_logger)
        
        with open(self.sp_onnx, "rb") as model:
            if not parser.parse(model.read()):
                for error in range(parser.num_errors):
                    logger.error("ONNX Parser Error: %s", parser.get_error(error))
                raise RuntimeError("Failed to parse SuperPoint ONNX.")
                
        # Setup dynamic shapes optimization profile
        profile = builder.create_optimization_profile()
        profile.set_shape("image", (1, 1, 128, 128), (1, 1, 256, 256), (1, 1, 1024, 1024))
        config.add_optimization_profile(profile)
        
        plan = builder.build_serialized_network(network, config)
        with open(self.sp_engine, "wb") as f:
            f.write(plan)
        logger.info("Saved SuperPoint TensorRT Engine to %s", self.sp_engine)

    def _export_lightglue_onnx(self):
        from lightglue import LightGlue
        matcher = LightGlue(features="superpoint").eval().to(self.device)
        wrapper = LightGlueONNXWrapper(matcher).eval().to(self.device)
        
        dummy_kpts0 = torch.randn(1, 100, 2).to(self.device)
        dummy_desc0 = torch.randn(1, 100, 256).to(self.device)
        dummy_kpts1 = torch.randn(1, 120, 2).to(self.device)
        dummy_desc1 = torch.randn(1, 120, 256).to(self.device)
        
        torch.onnx.export(
            wrapper,
            (dummy_kpts0, dummy_desc0, dummy_kpts1, dummy_desc1),
            self.lg_onnx,
            input_names=["kpts0", "desc0", "kpts1", "desc1"],
            output_names=["matches0", "scores0"],
            dynamic_axes={
                "kpts0": {1: "num_kpts0"},
                "desc0": {1: "num_kpts0"},
                "kpts1": {1: "num_kpts1"},
                "desc1": {1: "num_kpts1"},
                "matches0": {1: "num_matches"},
                "scores0": {1: "num_matches"},
            },
            opset_version=17
        )
        logger.info("Saved LightGlue ONNX to %s", self.lg_onnx)

    def _pad_to_fixed_size(self, tensor: torch.Tensor) -> torch.Tensor:
        """
        Pad an image tensor to FIXED_H × FIXED_W using zero-padding.

        This ensures torch.compile only compiles the model graph ONCE,
        preventing CUDAGraph JIT recompilation freezes that cause
        15-25 second stalls on dynamic input shapes.

        Args:
            tensor: (1, H, W) or (B, C, H, W) image tensor.

        Returns:
            Zero-padded tensor with size FIXED_H × FIXED_W on the spatial dimensions.
        """
        if len(tensor.shape) == 4:
            _, _, h, w = tensor.shape
        elif len(tensor.shape) == 3:
            _, h, w = tensor.shape
        else:
            raise ValueError(f"Unexpected tensor shape: {tensor.shape}")

        pad_h = max(0, self.FIXED_H - h)
        pad_w = max(0, self.FIXED_W - w)
        if pad_h > 0 or pad_w > 0:
            # torch.nn.functional.pad order: (left, right, top, bottom)
            tensor = torch.nn.functional.pad(tensor, (0, pad_w, 0, pad_h), mode='constant', value=0.0)
        return tensor

    def extract(self, gray_img: np.ndarray) -> Dict[str, torch.Tensor]:
        """Extract keypoints, descriptors, and scores from a grayscale image."""
        if self.use_trt:
            tensor = numpy_image_to_torch(gray_img).to(self.device)
            h, w = tensor.shape[2:]
            self.sp_context.set_input_shape("image", (1, 1, h, w))
            
            # Retrieve output bindings shapes
            shape_kpts = self.sp_context.get_tensor_shape("keypoints")
            shape_descs = self.sp_context.get_tensor_shape("descriptors")
            shape_scores = self.sp_context.get_tensor_shape("scores")
            
            # Allocate PyTorch tensors on GPU
            out_kpts = torch.empty(shape_kpts, dtype=torch.float32, device=self.device)
            out_descs = torch.empty(shape_descs, dtype=torch.float32, device=self.device)
            out_scores = torch.empty(shape_scores, dtype=torch.float32, device=self.device)
            
            # Bind pointers and run
            self.sp_context.set_tensor_address("image", tensor.data_ptr())
            self.sp_context.set_tensor_address("keypoints", out_kpts.data_ptr())
            self.sp_context.set_tensor_address("descriptors", out_descs.data_ptr())
            self.sp_context.set_tensor_address("scores", out_scores.data_ptr())
            
            self.sp_context.execute_v2([])
            return {
                "keypoints": out_kpts,
                "descriptors": out_descs,
                "scores": out_scores
            }
        else:
            tensor = numpy_image_to_torch(gray_img).to(self.device)
            # FIX 2: Pad to fixed dimensions to prevent torch.compile CUDAGraph recompilation
            if self.use_compile:
                tensor = self._pad_to_fixed_size(tensor)
            with torch.no_grad():
                return self.extractor.extract(tensor)

    def match(self, feats0: Dict[str, torch.Tensor], feats1: Dict[str, torch.Tensor]) -> Dict[str, List[torch.Tensor]]:
        """Match keypoints between image0 (feats0) and image1 (feats1)."""
        if self.use_trt:
            inputs = {
                "kpts0": feats0["keypoints"].cpu().numpy(),
                "desc0": feats0["descriptors"].cpu().numpy(),
                "kpts1": feats1["keypoints"].cpu().numpy(),
                "desc1": feats1["descriptors"].cpu().numpy(),
            }
            outputs = self.lg_session.run(None, inputs)
            matches0, scores0 = outputs
            return {
                "matches": [torch.from_numpy(matches0[0]).to(self.device)],
                "scores": [torch.from_numpy(scores0[0]).to(self.device)],
            }
        else:
            with torch.no_grad():
                result = self.matcher({"image0": feats0, "image1": feats1})
                return result

    def benchmark(self) -> Tuple[float, float]:
        """Execute 100 benchmarking runs and output mean and standard deviation latencies."""
        img0 = np.random.randint(0, 255, (256, 256), dtype=np.uint8)
        img1 = np.random.randint(0, 255, (256, 256), dtype=np.uint8)
        
        # Warmup
        for _ in range(10):
            f0 = self.extract(img0)
            f1 = self.extract(img1)
            _ = self.match(f0, f1)
            
        latencies = []
        for _ in range(100):
            t0 = time.perf_counter()
            f0 = self.extract(img0)
            f1 = self.extract(img1)
            _ = self.match(f0, f1)
            t1 = time.perf_counter()
            latencies.append((t1 - t0) * 1000.0)
            
        mean_lat = float(np.mean(latencies))
        std_lat = float(np.std(latencies))
        logger.info("[BENCHMARK] Use TRT=%s | Mean latency: %.2f ms (Std: %.2f ms)", self.use_trt, mean_lat, std_lat)
        return mean_lat, std_lat


# ── MAIN POSITION MATCHER CLASS ───────────────────────────────────────────────

# ── DYNAMIC INLIER THRESHOLD ─────────────────────────────────────────────────

def compute_dynamic_inlier_threshold(altitude_m: float) -> int:
    """
    Compute a dynamic RANSAC inlier threshold based on flight altitude.

    At low altitude (<30m), features are large and distinctive → require 10+ inliers.
    At high altitude (>50m), ground sample distance increases, features shrink,
    and 5-8 solid inliers from SuperPoint are genuinely valid locks.

    Returns:
        Minimum number of RANSAC inliers required to accept a homography.
    """
    if altitude_m >= 80.0:
        return 6   # High altitude: accept 6+ inliers (reduced GSD)
    elif altitude_m >= 50.0:
        return 8   # Medium-high: accept 8+ inliers
    elif altitude_m >= 30.0:
        return 10  # Medium: accept 10+ inliers
    else:
        return 12  # Low altitude: require 12+ inliers (rich features)


class SuperPointMatcher:
    def __init__(
        self,
        store,
        zoom: int = 18,

        camera_w: int = 960,
        camera_h: int = 720,
        confidence_threshold: float = 0.12,
        composite_radius: int = 2,
        lat_hint: float = 23.7243231,
        max_keypoints: int = 2048,
        enable_rotation_check: bool = False,
        ransac_threshold: float = 4.0,
    ) -> None:
        self._store = store
        self._zoom = zoom

        self._cam_w = camera_w
        self._cam_h = camera_h
        self._threshold = confidence_threshold
        self._comp_radius = composite_radius
        self._lat_hint = lat_hint
        self._enable_rotation = enable_rotation_check
        self._ransac_threshold = ransac_threshold
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Load models using the unified inference class
        self._engine = SuperPointLightGlueInference(
            max_keypoints=max_keypoints,
            use_trt=False,  # Force PyTorch since TRT fallback is happening anyway
            use_compile=False # Disable torch.compile to prevent CUDAGraph OOM leaks on dynamic keypoint counts
        )

        # CLAHE for contrast normalization
        self._clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))

        # Cache for composite features
        self._tile_feature_cache = collections.OrderedDict()

        logger.info(
            "SuperPointMatcher initialized: zoom=%d, "
            "threshold=%.2f, rotation_check=%s",
            zoom, confidence_threshold, enable_rotation_check,
        )

    def _extract_features(self, gray_img: np.ndarray) -> Dict:
        return self._engine.extract(gray_img)

    def _match_features(self, feats0: Dict, feats1: Dict) -> Tuple[np.ndarray, np.ndarray, int]:
        result = self._engine.match(feats0, feats1)
        
        kpts0 = feats0["keypoints"][0].cpu().numpy()
        kpts1 = feats1["keypoints"][0].cpu().numpy()
        matches = result["matches"][0].cpu().numpy()

        if len(matches) == 0:
            return np.zeros((0, 2)), np.zeros((0, 2)), 0

        matched_kpts0 = kpts0[matches[:, 0]]
        matched_kpts1 = kpts1[matches[:, 1]]
        return matched_kpts0, matched_kpts1, len(matches)

    def precompute_query_features(self, query_bgr: np.ndarray, altitude_m: float, heading_deg: float = 0.0) -> Dict[int, Dict]:
        query_bgr = _as_bgr(query_bgr)
        q_h, q_w = query_bgr.shape[:2]
        target_w, target_h = _compute_query_scale(
            altitude_m, q_w, q_h,
            self._lat_hint, self._zoom,
        )

        query_small = cv2.resize(query_bgr, (target_w, target_h), interpolation=cv2.INTER_AREA)
        query_gray = cv2.cvtColor(query_small, cv2.COLOR_BGR2GRAY)
        query_eq = self._clahe.apply(query_gray)

        # Camera frame is never rotated — tile alignment handled in match_at_tile
        return {0: self._extract_features(query_eq)}

    def match_at_tile(
        self,
        query_bgr: np.ndarray,
        center_tx: int,
        center_ty: int,
        altitude_m: float = 50.0,
        composite_radius: Optional[int] = None,
        precomputed_query_feats: Optional[Dict[int, Dict]] = None,
        heading_deg: float = 0.0,
        **kwargs,
    ) -> Tuple[Optional[Tuple[float, float]], float, Dict]:
        lost_frames = kwargs.get("lost_frames", 0)
        debug = {
            "strategy": "none",
            "H": None,
            "good_matches": [],
            "kp_q": [],
            "kp_t": [],
            "center_tx": center_tx,
            "center_ty": center_ty,
            "heading_deg": float(heading_deg) % 360.0,
            "n_matches": 0,
            "n_inliers": 0,
        }

        if altitude_m < MIN_MATCH_ALTITUDE_M:
            return None, 0.0, debug

        query_bgr = _as_bgr(query_bgr)
        rad = composite_radius if composite_radius is not None else self._comp_radius
        composite, off_x, off_y = build_composite(
            self._store, center_tx, center_ty, self._zoom, rad
        )
        if composite is None:
            return None, 0.0, debug

        q_h, q_w = query_bgr.shape[:2]
        target_w, target_h = _compute_query_scale(
            altitude_m, q_w, q_h,
            self._lat_hint, self._zoom,
        )

        comp_gray = cv2.cvtColor(composite, cv2.COLOR_BGR2GRAY)
        comp_eq = self._clahe.apply(comp_gray)

        # Query frame stays unrotated; tile is north-up aligned above
        query_small = cv2.resize(query_bgr, (target_w, target_h), interpolation=cv2.INTER_AREA)
        query_gray = cv2.cvtColor(query_small, cv2.COLOR_BGR2GRAY)
        query_eq = self._clahe.apply(query_gray)

        best_pos = None
        best_conf = 0.0
        best_heading = float(heading_deg) % 360.0
        best_rot_deg = 0.0
        best_inliers = 0
        best_n_matches = 0
        best_H = None
        best_matched_q = np.zeros((0, 2))
        best_matched_c = np.zeros((0, 2))
        best_scale = 1.0

        feats_query = (
            precomputed_query_feats[0]
            if precomputed_query_feats is not None and 0 in precomputed_query_feats
            else self._extract_features(query_eq)
        )

        # Determine rotation angles to try
        rot_angles = [0.0, 90.0, 180.0, 270.0] if self._enable_rotation else [0.0]

        for rot_deg in rot_angles:
            trial_heading = rot_deg if self._enable_rotation else heading_deg
            comp_eq_rot = _rotate_tile_north_up(comp_eq, trial_heading)

            tile_key = (center_tx, center_ty, rad, int(trial_heading) % 360)
            if tile_key in self._tile_feature_cache:
                feats_comp = self._tile_feature_cache.pop(tile_key)
                self._tile_feature_cache[tile_key] = feats_comp
            else:
                feats_comp = self._extract_features(comp_eq_rot)
                self._tile_feature_cache[tile_key] = feats_comp
                if len(self._tile_feature_cache) > 64:
                    self._tile_feature_cache.popitem(last=False)

            matched_q, matched_c, n_matches = self._match_features(feats_query, feats_comp)

            if self._enable_rotation:
                logger.info("[SP-ROT] rot=%d: n_matches=%d", int(rot_deg), n_matches)

            min_inliers = compute_dynamic_inlier_threshold(altitude_m)
            if lost_frames > 200:
                min_inliers = min(min_inliers, 6)

            if n_matches >= 4:
                if n_matches >= min_inliers:
                    H, mask = compute_homography_with_refinement(
                        query_eq, comp_eq_rot, matched_q, matched_c, self._ransac_threshold
                    )
                    if mask is not None and H is not None:
                        inliers = int(mask.sum())
                        if self._enable_rotation:
                            logger.info(
                                "[SP-ROT] rot=%d: RANSAC inliers=%d (min_required=%d, alt=%dm, lost_frames=%d)",
                                int(rot_deg), inliers, min_inliers, int(altitude_m), lost_frames
                            )
                        if inliers >= min_inliers:
                            valid_geom = _is_valid_homography(
                                H, target_w, target_h, target_w, target_h, inliers=inliers
                            )
                            if self._enable_rotation:
                                logger.info("[SP-ROT] rot=%d: Geometry valid=%s", int(rot_deg), valid_geom)

                            if valid_geom:
                                if inliers > best_inliers:
                                    cx_q = target_w / 2.0
                                    cy_q = target_h / 2.0
                                    pt = np.float32([[cx_q, cy_q]]).reshape(-1, 1, 2)
                                    mapped = cv2.perspectiveTransform(pt, H)[0][0]

                                    # Un-rotate mapped point back to North-up composite frame
                                    if trial_heading != 0.0:
                                        comp_w = comp_eq_rot.shape[1]
                                        comp_h = comp_eq_rot.shape[0]
                                        center_rot = (comp_w / 2.0, comp_h / 2.0)
                                        rot_mat = cv2.getRotationMatrix2D(center_rot, -trial_heading, 1.0)
                                        comp_pt = rot_mat @ np.array([mapped[0], mapped[1], 1.0])
                                        comp_x = comp_pt[0]
                                        comp_y = comp_pt[1]
                                    else:
                                        comp_x = mapped[0]
                                        comp_y = mapped[1]

                                    base_tx = center_tx - rad
                                    base_ty = center_ty - rad
                                    tile_dx = int(comp_x) // TILE_SIZE
                                    tile_dy = int(comp_y) // TILE_SIZE
                                    sub_px = comp_x - tile_dx * TILE_SIZE
                                    sub_py = comp_y - tile_dy * TILE_SIZE
                                    abs_tx = base_tx + tile_dx
                                    abs_ty = base_ty + tile_dy
                                    lat, lon = pixel_to_lat_lon(
                                        sub_px, sub_py, abs_tx, abs_ty, self._zoom
                                    )
                                    best_pos = (lat, lon)
                                    best_conf = min(1.0, inliers / 24.0)
                                    best_inliers = inliers
                                    best_n_matches = n_matches
                                    best_H = H
                                    best_matched_q = matched_q
                                    best_matched_c = matched_c
                                    best_heading = trial_heading
                                    best_rot_deg = rot_deg
                        else:
                            if self._enable_rotation:
                                logger.info(
                                    "[SP-ROT] rot=%d: REJECTED by dynamic inlier gate (inliers=%d < %d)",
                                    int(rot_deg), inliers, min_inliers
                                )
            else:
                if self._enable_rotation:
                    logger.info(
                        "[SP-ROT] rot=%d: REJECTED early (n_matches=%d < min_inliers=%d)",
                        int(rot_deg), n_matches, min_inliers
                    )

        debug["n_matches"] = best_n_matches
        debug["n_inliers"] = best_inliers
        debug["heading_deg"] = best_heading
        debug["rot_deg"] = best_rot_deg
        debug["H"] = best_H
        debug["scale"] = best_scale
        debug["matched_tile_img"] = composite
        debug["target_w"] = target_w
        debug["target_h"] = target_h

        if best_pos is not None:
            cv_kp_q = [cv2.KeyPoint(float(pt[0]), float(pt[1]), 1.0) for pt in best_matched_q]
            cv_kp_c = [cv2.KeyPoint(float(pt[0]), float(pt[1]), 1.0) for pt in best_matched_c]
            cv_matches = [cv2.DMatch(idx, idx, 0.0) for idx in range(len(best_matched_q))]
            debug["kp_q"] = cv_kp_q
            debug["kp_t"] = cv_kp_c
            debug["good_matches"] = cv_matches

        if best_pos is not None:
            debug["strategy"] = f"superpoint(rot={best_heading:.0f}°,inliers={best_inliers})"
            return best_pos, best_conf, debug

        debug["strategy"] = "no_lock"
        return None, best_conf, debug


# ── HELPER FUNCTIONS ──────────────────────────────────────────────────────────

def build_composite(store, center_tx: int, center_ty: int, zoom: int, radius: int) -> Tuple[Optional[np.ndarray], int, int]:
    if radius == 0:
        tile = store.get_tile(zoom, center_tx, center_ty)
        if tile is None:
            return None, 0, 0
        if tile.shape[0] != TILE_SIZE or tile.shape[1] != TILE_SIZE:
            tile = cv2.resize(tile, (TILE_SIZE, TILE_SIZE))
        return tile, 0, 0

    size = (2 * radius + 1) * TILE_SIZE
    comp = np.zeros((size, size, 3), dtype=np.uint8)
    filled = 0

    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            tx = center_tx + dx
            ty = center_ty + dy
            tile = store.get_tile(zoom, tx, ty)
            if tile is not None:
                x0 = (dx + radius) * TILE_SIZE
                y0 = (dy + radius) * TILE_SIZE
                if tile.shape[0] != TILE_SIZE or tile.shape[1] != TILE_SIZE:
                    tile = cv2.resize(tile, (TILE_SIZE, TILE_SIZE))
                comp[y0:y0+TILE_SIZE, x0:x0+TILE_SIZE] = tile
                filled += 1
    if filled == 0:
        return None, 0, 0
    return comp, radius * TILE_SIZE, radius * TILE_SIZE


def _is_valid_homography(H: np.ndarray, w: float, h: float, target_w: float, target_h: float, inliers: Optional[int] = None) -> bool:
    if H is None:
        return False
    corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
    projected = cv2.perspectiveTransform(corners, H)
    if projected is None or len(projected) != 4:
        return False
    p = projected.reshape(4, 2)
    
    edges = [p[1] - p[0], p[2] - p[1], p[3] - p[2], p[0] - p[3]]
    cross_products = []
    for i in range(4):
        v0 = edges[i]
        v1 = edges[(i + 1) % 4]
        cross_products.append(v0[0] * v1[1] - v0[1] * v1[0])
    
    num_pos = sum(1 for c in cross_products if c > 0)
    num_neg = sum(1 for c in cross_products if c < 0)
    
    is_valid = num_pos == 4 or num_neg == 4
    if inliers is not None and inliers >= 6:
        logger.info(
            "[GEOM_CHECK] inliers=%d: corners=%s -> projected=%s, cross_products=%s, pos=%d, neg=%d, valid=%s",
            inliers, [[0, 0], [w, 0], [w, h], [0, h]], p.tolist(), cross_products, num_pos, num_neg, is_valid
        )
    return is_valid



def _compute_query_scale(
    altitude_m: float, cam_w: int, cam_h: int,
    lat: float, zoom: int,
) -> Tuple[int, int]:
    import config
    ground_w = config.ground_width_m(altitude_m)
    meters_per_pixel_tile = (
        156543.03392 * math.cos(math.radians(lat)) / (2 ** zoom)
    )
    tile_gsd_total = meters_per_pixel_tile * TILE_SIZE
    scale = ground_w / tile_gsd_total
    
    target_w = int(round(TILE_SIZE * scale))
    target_h = int(round(target_w * (cam_h / cam_w)))
    
    # Restrict resize range
    target_w = max(64, min(1024, target_w))
    target_h = max(64, min(1024, target_h))
    return target_w, target_h
