"""The driver for the road: follows it, goes around obstacles, and never trusts a command alone.

Every step, the driving network says how it would steer, the road finder where the road is, and
car/go_around.py which of them to follow. Then the guard slows the car down so that it can always
stop before it touches something.

On a free road, the safety layer (car/safety.py) checks the command too, as always. Its 15 cm of
distance are more than there is beside an obstacle. So while the car goes around one, the safety
layer still checks the age of the image and the sensors, and the guard alone keeps the distance.
"""

import math
from collections.abc import Callable, Sequence

import numpy as np

from car.config import (
    CarConfig,
    DistanceRingConfig,
    GoAroundConfig,
    ParkingGuardConfig,
    SafetyConfig,
)
from car.go_around import GoAround
from car.interfaces import Actuator, Camera, Command, DistanceRing
from car.parking_guard import ParkingGuard
from car.policy import Policy
from car.road import RoadFinder
from car.safety import SafetyLayer
from car.surround import PathSensor, is_valid

Motion = Callable[[], tuple[float, float, float]]  # forward, left and turned since the last call


class _LastReading:
    """The ring, read once in every step and then used by everything."""

    def __init__(self) -> None:
        self.values: Sequence[float | None] = ()

    def read(self) -> Sequence[float | None]:
        return self.values


class RoadDriver:
    def __init__(
        self,
        policy: Policy,
        road_finder: RoadFinder,
        car: CarConfig,
        ring: DistanceRingConfig,
        around: GoAroundConfig,
        guard: ParkingGuardConfig,
        safety: SafetyConfig,
        road_width_m: float,
    ) -> None:
        self._policy, self._road_finder = policy, road_finder
        self.around = GoAround(around, ring, car, road_width_m)
        self.guard = ParkingGuard(1, guard, ring, car)
        self.safety = SafetyLayer(safety, 1 / car.control_rate_hz)
        self._ring = ring
        self._reading = _LastReading()
        self._path = PathSensor(self._reading, ring, car)

    def step(
        self,
        camera: Camera,
        ring: DistanceRing,
        actuator: Actuator,
        motion: Motion,
        clock: Callable[[], float],
    ) -> Command | None:
        """Look, decide, check, act. None if the car was told to stop for good."""
        command = None
        if not self.safety.stopped:
            try:
                command = self._decide(camera, ring, motion, clock)
            except Exception as error:  # whatever went wrong, the car must stop
                self.safety.stop(f"{type(error).__name__}: {error}")
        if command is None:
            actuator.stop()
        else:
            actuator.apply(command)
        return command

    def _decide(
        self, camera: Camera, ring: DistanceRing, motion: Motion, clock: Callable[[], float]
    ) -> Command | None:
        frame = camera.read()
        self._reading.values = ring.read()
        valid = all(map(is_valid, self._reading.values))
        driven = motion()
        self.guard.moved(*(np.array([value]) for value in driven))
        self.around.moved(*driven)
        normal = self._policy(frame)
        if not valid:
            return self.safety.check(Command(normal.steering, 0.0), frame.t, None, clock())
        if not (math.isfinite(normal.steering) and math.isfinite(normal.speed)):
            return self.safety.check(normal, frame.t, self._ring.max_range_m, clock())
        smooth = self.guard.smooth(np.array(self._reading.values, dtype=float)[None])
        wanted = self.around.command(self._road_finder(frame), smooth[0], normal)
        steering, speed = self.guard.limit(
            smooth, np.array([wanted.steering]), np.array([wanted.speed])
        )
        wanted = Command(float(steering[0]), float(speed[0]))
        free = self._ring.max_range_m
        if not self.around.active:
            free = self._path.read(wanted.steering, self.safety.looks_backwards(wanted, clock()))
        return self.safety.check(wanted, frame.t, free, clock())
