"""Where on a flat floor the camera looks."""

import math

import numpy as np

from car.config import CameraConfig


def focal_length_px(camera: CameraConfig) -> float:
    return camera.image_width_px / 2 / math.tan(camera.horizontal_fov_rad / 2)


def floor_points(camera: CameraConfig, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return where the rays of every column meet the floor, and which rows miss it.

    Points are x (forward), y (left) in the car frame, shaped len(rows) x width x 2.
    Rows may be fractions. Pixel centres are whole numbers, so the image centre is at
    (width - 1) / 2, (height - 1) / 2.
    """
    focal = focal_length_px(camera)
    right = (np.arange(camera.image_width_px) - (camera.image_width_px - 1) / 2) / focal
    down = (rows - (camera.image_height_px - 1) / 2) / focal

    # Ray directions for a camera pitched down from horizontal.
    cos, sin = math.cos(camera.pitch_down_rad), math.sin(camera.pitch_down_rad)
    forward = cos - down * sin
    descent = sin + down * cos

    above_horizon = descent <= 1e-6
    reach = camera.height_m / np.where(above_horizon, 1.0, descent)
    x = np.repeat((camera.forward_offset_m + reach * forward)[:, None], len(right), axis=1)
    y = -np.outer(reach, right)
    return np.stack((x, y), axis=-1).astype(np.float32), above_horizon
