import numpy as np
import cv2
import math

# Let's define camera intrinsics
w, h = 640, 480
fov = 75.0
focal_x = (w / 2.0) / math.tan(math.radians(fov / 2.0))
cx = w / 2.0
cy = h / 2.0
K = np.array([
    [focal_x, 0.0, cx],
    [0.0, focal_x, cy],
    [0.0, 0.0, 1.0]
], dtype=np.float32)
K_inv = np.linalg.inv(K)

# Let's say the drone pitches nose down by -15 degrees (pitch_deg = -15)
pitch_deg = -15.0
pitch_rad = math.radians(pitch_deg)

Rx = np.array([
    [1.0, 0.0, 0.0],
    [0.0, math.cos(pitch_rad), -math.sin(pitch_rad)],
    [0.0, math.sin(pitch_rad), math.cos(pitch_rad)]
], dtype=np.float32)

# Now, let's take a 3D point on the ground (level plane: z = altitude, e.g. 100m)
# Let's say the point is at x_world = 0, y_world = 0, z_world = 100
P_world = np.array([0, 0, 100], dtype=np.float32)

# If the camera is level, the point in camera coordinates is just P_world
# Its pixel projection in the level camera is:
p_level_hom = K @ P_world
p_level = p_level_hom[:2] / p_level_hom[2]
print("Level pixel projection:", p_level)

# If the camera is pitched, the point in the camera coordinates is rotated by the camera rotation.
# Wait, if the camera is rotated by Rx, then the coordinates of the point in the camera frame are Rx_inv @ P_world = Rx.T @ P_world.
# Let's check this:
# In the tilted camera frame, the point is at P_tilted = Rx @ P_world or Rx.T @ P_world?
# Let's see: if the camera tilts forward, a point directly below the drone (y_world = 0) is now behind the camera's optical axis,
# so in the camera frame, its y coordinate should be positive (moved down/backward in the image).
# Let's calculate both:
P_tilted_1 = Rx @ P_world
P_tilted_2 = Rx.T @ P_world

p_tilted_hom_1 = K @ P_tilted_1
p_tilted_1 = p_tilted_hom_1[:2] / p_tilted_hom_1[2]
print("Tilted 1 (Rx) pixel projection:", p_tilted_1)

p_tilted_hom_2 = K @ P_tilted_2
p_tilted_2 = p_tilted_hom_2[:2] / p_tilted_hom_2[2]
print("Tilted 2 (Rx.T) pixel projection:", p_tilted_2)

# Let's check which homography H maps p_tilted to p_level:
# We want H @ p_tilted = p_level (in homogeneous coordinates)
# If H = K @ Rx @ K_inv:
H1 = K @ Rx @ K_inv
p_mapped_1 = H1 @ np.array([p_tilted_1[0], p_tilted_1[1], 1.0])
p_mapped_1 = p_mapped_1[:2] / p_mapped_1[2]
print("Mapped 1 with H=K@Rx@K_inv:", p_mapped_1)

# If H = K @ Rx.T @ K_inv:
H2 = K @ Rx.T @ K_inv
p_mapped_2 = H2 @ np.array([p_tilted_2[0], p_tilted_2[1], 1.0])
p_mapped_2 = p_mapped_2[:2] / p_mapped_2[2]
print("Mapped 2 with H=K@Rx.T@K_inv:", p_mapped_2)

# Let's check if H1 maps p_tilted_2 to p_level:
p_mapped_3 = H1 @ np.array([p_tilted_2[0], p_tilted_2[1], 1.0])
p_mapped_3 = p_mapped_3[:2] / p_mapped_3[2]
print("Mapped p_tilted_2 with H=K@Rx@K_inv:", p_mapped_3)

# Let's check if H2 maps p_tilted_1 to p_level:
p_mapped_4 = H2 @ np.array([p_tilted_1[0], p_tilted_1[1], 1.0])
p_mapped_4 = p_mapped_4[:2] / p_mapped_4[2]
print("Mapped p_tilted_1 with H=K@Rx.T@K_inv:", p_mapped_4)
