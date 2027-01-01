"""The boundary between the control loop and the car, simulated or real.

Units are SI. The car frame has x forward and y left, with its origin at the
centre of the rear axle. Positive steering means left.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class Command:
    steering: float  # -1 (right) .. 1 (left)
    speed: float  # target speed, m/s, negative = backwards


@dataclass(frozen=True)
class Frame:
    image: np.ndarray  # RGB uint8, height x width x 3
    t: float  # capture time, seconds, monotonic


class Camera(Protocol):
    def read(self) -> Frame: ...


class Actuator(Protocol):
    def apply(self, cmd: Command) -> None: ...

    def stop(self) -> None: ...


class DistanceRing(Protocol):
    def read(self) -> Sequence[float | None]:
        """Distances in metres all around the car, None for an invalid reading.

        The sensor that looks ahead comes first and the others follow counter-clockwise. A sensor
        with several zones gives one value per zone, also counter-clockwise.
        """
        ...


class DistanceSensor(Protocol):
    def read(self, steering: float, backwards: bool = False) -> float | None:
        """Return the free distance on the path of a car that steers like this, in metres.

        None means that the reading is invalid, or that this direction cannot be measured.
        """
        ...
