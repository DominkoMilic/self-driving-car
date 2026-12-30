"""The track drawn once from above, as an image of the whole world.

Row 0 is the top of the world (largest y) and column 0 is the left (smallest x).
"""

import cv2
import numpy as np

from car.config import TrackConfig
from sim.track import Track

SUBPIXEL_BITS = 4  # OpenCV draws at 1/16 pixel precision


def world_to_texture(points: np.ndarray, config: TrackConfig) -> np.ndarray:
    """Convert world x, y (last axis) to texture column, row. Pixel centres are whole numbers."""
    half_world = config.world_size_m / 2
    column = (points[..., 0] + half_world) * config.texture_px_per_m - 0.5
    row = (half_world - points[..., 1]) * config.texture_px_per_m - 0.5
    return np.stack((column, row), axis=-1)


def draw_track(track: Track, config: TrackConfig) -> np.ndarray:
    """Return the world as an RGB image: plain floor, solid edges, dashed centre line."""
    size = round(config.world_size_m * config.texture_px_per_m)
    texture = np.full((size, size, 3), config.floor_rgb, dtype=np.uint8)

    distances = np.linspace(0.0, track.length_m, len(track.centerline), endpoint=False)
    outer = track.road_width_m / 2
    inner = outer - config.edge_line_width_m
    for side in (-1, 1):
        _fill(
            texture,
            [_offset_curve(track, distances, side * d) for d in (inner, outer)],
            config,
        )

    dash_count = round(track.length_m / (config.center_dash_m + config.center_gap_m))
    period = track.length_m / dash_count
    dash = period * config.center_dash_m / (config.center_dash_m + config.center_gap_m)
    half_width = config.center_line_width_m / 2
    for i in range(dash_count):
        along = i * period + np.linspace(0.0, dash, 10)
        left = _offset_curve(track, along, half_width)
        right = _offset_curve(track, along, -half_width)
        _fill(texture, [np.concatenate((left, right[::-1]))], config)
    return texture


def _offset_curve(track: Track, distances: np.ndarray, offset: float) -> np.ndarray:
    """Points beside the centre line. A positive offset is on the left."""
    poses = np.array([track.pose_at(d) for d in distances])
    x, y, heading = poses.T
    return np.column_stack((x - offset * np.sin(heading), y + offset * np.cos(heading)))


def _fill(texture: np.ndarray, outlines: list[np.ndarray], config: TrackConfig) -> None:
    """Fill the area inside one outline, or between two nested outlines."""
    scale = 2**SUBPIXEL_BITS
    polygons = [
        np.round(world_to_texture(outline, config) * scale).astype(np.int32) for outline in outlines
    ]
    cv2.fillPoly(texture, polygons, config.line_rgb, lineType=cv2.LINE_AA, shift=SUBPIXEL_BITS)
