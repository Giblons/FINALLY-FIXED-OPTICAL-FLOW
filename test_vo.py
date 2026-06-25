import math
import config
from vision_pipeline.visual_odometry import VisualOdometry
import numpy as np

config.current_fov = 146.0
vo = VisualOdometry(camera_fov_deg=146.0)

print(f"vo.fov = {vo.fov}")
print(f"vo.K focal length = {vo.K[0,0]}")

# Try process_frame mock
vo.pitch_deg = 5.0
vo.roll_deg = 0.0

import cv2
gray = np.zeros((480, 640), dtype=np.uint8)

vo.process_frame(gray, altitude_m=10.0, heading_deg=0.0)
