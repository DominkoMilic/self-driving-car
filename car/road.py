"""Where the road is, seen by the camera.

A small network looks at the image and gives places on the middle of the road: beside the rear
axle, and then every 20 cm along the road. Unlike steering, this also works as a map: obstacles
can be placed on it, and the car can follow it at another distance from the middle.
"""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import onnxruntime

from car.config import CameraConfig
from car.interfaces import Frame
from car.policy import network_input

SPACING_M = 0.2
POINTS = 11  # up to 2 m along the road

RoadFinder = Callable[[Frame], np.ndarray]  # POINTS x 2, forward and left of the rear axle


class RoadNetwork:
    """A RoadFinder with the exported network."""

    def __init__(self, path: Path, camera: CameraConfig) -> None:
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 1
        self._session = onnxruntime.InferenceSession(
            str(path), options, providers=["CPUExecutionProvider"]
        )
        self._input_name = self._session.get_inputs()[0].name
        self._camera = camera

    def __call__(self, frame: Frame) -> np.ndarray:
        batch = network_input(frame, self._camera)
        return self._session.run(None, {self._input_name: batch})[0][0]


class RoadMap:
    """Turns places around the car into places on the road, and back."""

    def __init__(self, points: np.ndarray) -> None:
        self._points = points
        steps = np.diff(points, axis=0)
        lengths = np.maximum(np.linalg.norm(steps, axis=1), 1e-6)
        self._directions = steps / lengths[:, None]
        self._lengths = lengths
        self._starts = np.concatenate([[0.0], np.cumsum(lengths)[:-1]])

    @property
    def heading_rad(self) -> float:
        """Of the road beside the car, seen from the car. Positive: the road goes to the left."""
        # The first two pieces point where the road goes half a piece and one and a half pieces
        # further on. In a bend, beside the car it still goes another way.
        first, second = np.arctan2(self._directions[:2, 1], self._directions[:2, 0])
        return float(1.5 * first - 0.5 * second)

    @property
    def bend_per_m(self) -> float:
        """How much the road turns in every metre, in radians. Positive: to the left."""
        angles = np.arctan2(self._directions[:4, 1], self._directions[:4, 0])
        return float((angles[3] - angles[0]) / (self._starts[3] - self._starts[0]))

    def locate(self, places: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Metres along the road from beside the rear axle, and metres left of its middle.

        The road goes on straight behind the car and after the last point.
        """
        offsets = places[:, None, :] - self._points[None, :-1]
        along = (offsets * self._directions).sum(axis=2)
        low = np.zeros(len(self._lengths))
        low[0] = -np.inf
        high = self._lengths.copy()
        high[-1] = np.inf
        nearest = np.clip(along, low, high)
        missing = offsets - nearest[..., None] * self._directions
        best = (missing**2).sum(axis=2).argmin(axis=1)
        rows = np.arange(len(places))
        d, o = self._directions[best], offsets[rows, best]
        aside = np.hypot(*missing[rows, best].T)
        sign = np.sign(d[:, 0] * o[:, 1] - d[:, 1] * o[:, 0])
        return self._starts[best] + nearest[rows, best], sign * aside

    def place(self, along_m: float, left_m: float) -> tuple[float, float]:
        """Forward and left of the rear axle, for a place on the road."""
        i = int(np.clip(np.searchsorted(self._starts, along_m, side="right") - 1, 0, None))
        direction = self._directions[i]
        x, y = self._points[i] + (along_m - self._starts[i]) * direction
        return float(x - left_m * direction[1]), float(y + left_m * direction[0])
