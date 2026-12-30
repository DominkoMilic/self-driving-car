"""The boundary between the control loop and the car, simulated or real.

Units are SI. The car frame has x forward and y left, with its origin at the
centre of the rear axle. Positive steering means left.
"""

from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class Command:
    steering: float  # -1 (right) .. 1 (left)
    speed: float  # target speed, m/s, never negative


@dataclass(frozen=True)
class Frame:
    image: np.ndarray  # RGB uint8, height x width x 3
    t: float  # capture time, seconds, monotonic


class Camera(Protocol):
    def read(self) -> Frame: ...


class Actuator(Protocol):
    def apply(self, cmd: Command) -> None: ...

    def stop(self) -> None: ...


class DistanceSensor(Protocol):
    def read(self) -> float | None:
        """Return the distance in metres, or None for an invalid reading."""
        ...
