"""The only place where camera images are cropped and resized.

Training and driving must both use this, so the network always sees the same kind of image.
"""

import cv2
import numpy as np

from car.config import CameraConfig


def preprocess(image: np.ndarray, camera: CameraConfig) -> np.ndarray:
    """Turn an RGB camera image into the RGB uint8 network input."""
    expected = (camera.image_height_px, camera.image_width_px, 3)
    if image.shape != expected or image.dtype != np.uint8:
        raise ValueError(f"expected uint8 {expected}, got {image.dtype} {image.shape}")
    cropped = image[camera.crop_top_row : camera.crop_end_row]
    size = (camera.input_width_px, camera.input_height_px)
    return cv2.resize(cropped, size, interpolation=cv2.INTER_AREA)
