"""Simulated pinhole camera looking at a flat floor.

A distant image row covers a long strip of floor (about 0.2 m at 2 m away). A single
sample per row would miss lines inside it, so distant rows average several samples, as a
real pixel does. Close rows need only one.
"""

import math

import cv2
import numpy as np

from car.config import CameraConfig, TrackConfig
from sim.texture import world_to_texture

MAX_SAMPLES_PER_ROW = 32  # rows next to the horizon reach arbitrarily far


class FloorCamera:
    """Renders what the car's camera sees of a top-down floor texture.

    Where each ray hits the floor, relative to the car, is computed once. Each frame
    then only moves those points to the car's pose.
    """

    def __init__(
        self,
        camera: CameraConfig,
        track: TrackConfig,
        *,
        network_rows_only: bool = False,
        margin_px: int = 0,
    ) -> None:
        """`network_rows_only` leaves the rows black that `preprocess` removes anyway.

        `margin_px` keeps some rows around them, for effects that mix neighbouring rows.
        """
        self._camera = camera
        self._track = track
        self._rows = slice(0, camera.image_height_px)
        if network_rows_only:
            first = max(camera.crop_top_row - margin_px, 0)
            end = min(camera.crop_end_row + margin_px, camera.image_height_px)
            self._rows = slice(first, end)
        counts = samples_per_row(camera)[self._rows]
        first_samples = np.cumsum(counts) - counts
        rows = [r - 0.5 + (np.arange(n) + 0.5) / n for r, n in enumerate(counts, self._rows.start)]
        self._floor_points, self._above_horizon = floor_points(camera, np.concatenate(rows))
        self._first_samples = first_samples
        self._counts = counts[:, None, None]

    def render(self, texture: np.ndarray, x: float, y: float, heading: float) -> np.ndarray:
        """Return the RGB view with the car's rear axle centre at x, y."""
        cos, sin = math.cos(heading), math.sin(heading)
        rotation = np.array([[cos, sin], [-sin, cos]], dtype=np.float32)  # for row vectors
        world = self._floor_points @ rotation + np.array([x, y], dtype=np.float32)
        samples = cv2.remap(
            texture,
            world_to_texture(world, self._track),
            None,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=self._track.floor_rgb,
        )
        samples[self._above_horizon] = self._camera.background_rgb
        totals = np.add.reduceat(samples, self._first_samples, axis=0, dtype=np.uint16)
        size = (self._camera.image_height_px, self._camera.image_width_px, 3)
        image = np.zeros(size, dtype=np.uint8)
        image[self._rows] = totals // self._counts
        return image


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


def samples_per_row(camera: CameraConfig) -> np.ndarray:
    """Choose how many samples each image row needs for the strip of floor it covers."""
    edges = np.arange(camera.image_height_px + 1) - 0.5
    points, above_horizon = floor_points(camera, edges)
    distance = points[:, 0, 0].astype(float)
    counts = np.ceil((distance[:-1] - distance[1:]) / camera.floor_sample_m)
    counts[above_horizon[:-1]] = MAX_SAMPLES_PER_ROW  # contains the horizon
    counts[above_horizon[1:]] = 1  # only background
    return np.clip(counts, 1, MAX_SAMPLES_PER_ROW).astype(int)
