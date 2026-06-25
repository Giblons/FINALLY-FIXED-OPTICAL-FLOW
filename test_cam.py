import config
from vision_pipeline.camera_model import UAVCameraModel

config.current_fov = 146.0
c1 = UAVCameraModel(fov_deg=146.0, image_w=640, image_h=480)
print("fov 146 focal:", c1._calib_focal_px)

config.current_fov = 73.0
c2 = UAVCameraModel(fov_deg=73.0, image_w=640, image_h=480)
print("fov 73 focal:", c2._calib_focal_px)

