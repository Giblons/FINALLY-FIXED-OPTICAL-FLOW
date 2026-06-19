import cv2
import numpy as np
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from map_database.mbtiles_store import MBTilesStore
from vision_pipeline.superpoint_matcher import SuperPointMatcher, _is_valid_homography, build_composite, _compute_query_scale

print("Loading database...")
store = MBTilesStore("databases/google_sat.mbtiles")
store.load()

# Initialize matcher
matcher = SuperPointMatcher(
    store=store,
    zoom=18,
    camera_fov_deg=75.0,
    confidence_threshold=0.15,
)

# Load frame 150
frame = cv2.imread("tests/frames/frame_0150.jpg")
if frame is None:
    print("Error: Could not load frame 150!")
    sys.exit(1)

print(f"Loaded frame shape: {frame.shape}")
w_orig, h_orig = frame.shape[1], frame.shape[0]
matcher._cam_w = w_orig
matcher._cam_h = h_orig


# spatial sweep over 5x5 grid centered at 218725, 113280
print("Running spatial grid sweep...")
cx, cy = 218725, 113280
fov = 104.0
alt = 120.0
target_w, target_h = _compute_query_scale(alt, fov, w_orig, h_orig, 23.724, 18)

query_small = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_AREA)
query_gray = cv2.cvtColor(query_small, cv2.COLOR_BGR2GRAY)
query_eq = matcher._clahe.apply(query_gray)

for dx in range(-2, 3):
    for dy in range(-2, 3):
        tx, ty = cx + dx, cy + dy
        composite, off_x, off_y = build_composite(store, tx, ty, 18, 2)
        if composite is None:
            continue
            
        comp_gray = cv2.cvtColor(composite, cv2.COLOR_BGR2GRAY)
        comp_eq = matcher._clahe.apply(comp_gray)
        feats_comp = matcher._extract_features(comp_eq)
        
        for rot_deg in [0, 90, 180, 270]:
            if rot_deg == 0:
                rotated = query_eq
            elif rot_deg == 90:
                rotated = cv2.rotate(query_eq, 0)
            elif rot_deg == 180:
                rotated = cv2.rotate(query_eq, 1)
            elif rot_deg == 270:
                rotated = cv2.rotate(query_eq, 2)
                
            feats_query = matcher._extract_features(rotated)
            matched_q, matched_c, n_matches = matcher._match_features(feats_query, feats_comp)
            
            if n_matches >= 4:
                H, mask = cv2.findHomography(
                    matched_q.reshape(-1, 1, 2),
                    matched_c.reshape(-1, 1, 2),
                    cv2.RANSAC, 10.0, maxIters=2000,
                )
                if H is not None:
                    inliers = int(mask.sum())
                    is_val = _is_valid_homography(H, rotated.shape[1], rotated.shape[0], target_w, target_h)
                    if inliers >= 8:
                        print(f"GRID LOCK! Tile=({tx},{ty}), Rot={rot_deg}° | Matches: {n_matches}, Inliers: {inliers}, Convex: {is_val}")














