"""Random closed tracks and the car's position relative to them.

The world is a square centred on the origin. Tracks run counter-clockwise, so the
inside of the track is on the left.
"""

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from car.config import TrackConfig

DENSE_POINTS = 20_000  # samples of the exact curve, before equal-spacing resampling
MAX_ATTEMPTS = 1_000


@dataclass(frozen=True)
class TrackPosition:
    progress_m: float  # distance along the centre line from its first point
    center_error_m: float  # signed distance to the centre line, positive = left of it
    road_heading_rad: float  # direction of the road there, in world frame


class Track:
    """A closed centre line. The last point connects back to the first."""

    def __init__(self, centerline: np.ndarray, road_width_m: float) -> None:
        self.centerline = centerline
        self.road_width_m = road_width_m
        self._segments = np.roll(centerline, -1, axis=0) - centerline
        self._segment_lengths = np.linalg.norm(self._segments, axis=1)
        ends = np.cumsum(self._segment_lengths)
        self._segment_starts = ends - self._segment_lengths
        self.length_m = float(ends[-1])

    def locate(self, x: float, y: float) -> TrackPosition:
        """Project a point onto the nearest part of the centre line."""
        offsets = np.array([x, y]) - self.centerline
        along = np.sum(offsets * self._segments, axis=1) / self._segment_lengths**2
        along = np.clip(along, 0.0, 1.0)
        distances = np.linalg.norm(offsets - along[:, None] * self._segments, axis=1)
        i = int(np.argmin(distances))
        progress = self._segment_starts[i] + along[i] * self._segment_lengths[i]
        dx, dy = self._segments[i]
        cross = dx * offsets[i, 1] - dy * offsets[i, 0]
        return TrackPosition(
            progress_m=float(progress % self.length_m),
            center_error_m=float(np.copysign(distances[i], cross)),
            road_heading_rad=float(np.arctan2(dy, dx)),
        )

    def pose_at(self, progress_m: float) -> tuple[float, float, float]:
        """Return x, y and heading on the centre line at a distance along it."""
        progress_m %= self.length_m
        i = int(np.searchsorted(self._segment_starts, progress_m, side="right")) - 1
        fraction = (progress_m - self._segment_starts[i]) / self._segment_lengths[i]
        x, y = self.centerline[i] + fraction * self._segments[i]
        dx, dy = self._segments[i]
        return float(x), float(y), float(np.arctan2(dy, dx))

    def is_off_track(self, x: float, y: float) -> bool:
        """True when the point is more than half a road width from the centre line."""
        return abs(self.locate(x, y).center_error_m) > self.road_width_m / 2


def generate_track(seed: int, config: TrackConfig) -> Track:
    """Draw random tracks until one obeys every limit. The same seed gives the same track."""
    rng = np.random.default_rng(seed)
    for _ in range(MAX_ATTEMPTS):
        track = try_random_track(rng, config)
        if track is not None:
            return track
    raise RuntimeError(f"no valid track for seed {seed} in {MAX_ATTEMPTS} attempts")


def try_random_track(rng: np.random.Generator, config: TrackConfig) -> Track | None:
    """Draw one random track. Return None if it breaks a limit."""
    base_radius = rng.uniform(*config.base_radius_m)
    k = np.arange(config.harmonics[0], config.harmonics[1] + 1)
    amplitudes = rng.uniform(0.0, 1.0, len(k)) / k
    amplitudes *= rng.uniform(*config.amplitude_sum) / amplitudes.sum()
    phases = rng.uniform(0.0, 2 * np.pi, len(k))

    theta = np.linspace(0.0, 2 * np.pi, DENSE_POINTS + 1)
    angles = np.outer(theta, k) + phases
    r = base_radius * (1 + np.cos(angles) @ amplitudes)
    dr = base_radius * (-np.sin(angles) @ (amplitudes * k))
    ddr = base_radius * (-np.cos(angles) @ (amplitudes * k**2))

    curvature = (r**2 + 2 * dr**2 - r * ddr) / (r**2 + dr**2) ** 1.5
    if np.abs(curvature).max() > 1 / config.min_curve_radius_m:
        return None

    curve = np.column_stack((r * np.cos(theta), r * np.sin(theta)))
    if np.abs(curve).max() + config.road_width_m / 2 > config.world_size_m / 2:
        return None

    centerline = _resample_equally(curve, config.centerline_points)
    track = Track(centerline, config.road_width_m)
    if _comes_too_close(track, config):
        return None
    return track


def _resample_equally(closed_curve: np.ndarray, count: int) -> np.ndarray:
    """Return `count` equally spaced points. The input repeats its first point at the end."""
    steps = np.linalg.norm(np.diff(closed_curve, axis=0), axis=1)
    distance = np.concatenate(([0.0], np.cumsum(steps)))
    targets = np.linspace(0.0, distance[-1], count, endpoint=False)
    return np.column_stack([np.interp(targets, distance, axis) for axis in closed_curve.T])


def _comes_too_close(track: Track, config: TrackConfig) -> bool:
    """True when two parts that are far apart along the road are close in space."""
    pairs = cKDTree(track.centerline).query_pairs(config.min_separation_m, output_type="ndarray")
    count = len(track.centerline)
    steps_apart = np.abs(pairs[:, 0] - pairs[:, 1])
    steps_apart = np.minimum(steps_apart, count - steps_apart)
    along_road = steps_apart * track.length_m / count
    return bool(np.any(along_road > config.separation_ignore_m))
