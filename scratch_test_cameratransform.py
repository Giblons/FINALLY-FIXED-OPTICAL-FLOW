import sys
import numpy as np
try:
    import cameratransform as ct
    print("cameratransform version:", ct.__version__)
except Exception as e:
    print("Failed to import cameratransform:", e)
    sys.exit(1)

# Let's create a camera model with FOV 90, image 640x480
cam = ct.Camera(
    ct.RectilinearProjection(
        focallength_px=(640/2.0) / np.tan(np.radians(90.0/2.0)),
        image=(640, 480),
    ),
    ct.SpatialOrientation(
        elevation_m=100.0,
        tilt_deg=0.0,
        heading_deg=0.0,
        roll_deg=0.0,
    ),
)
cam.setGPSpos(23.45, 120.28, 100.0)

print("Nadir Center:", cam.gpsFromImage([320, 240]))
print("Nadir top-center [320, 0]:", cam.gpsFromImage([320, 0]))

# Let's tilt camera by +10 degrees tilt (tilt is nose-down? or pitch?)
cam.orientation.tilt_deg = 10.0
print("Tilt +10 center [320, 240]:", cam.gpsFromImage([320, 240]))

# Let's check roll +10
cam.orientation.tilt_deg = 0.0
cam.orientation.roll_deg = 10.0
print("Roll +10 center [320, 240]:", cam.gpsFromImage([320, 240]))
