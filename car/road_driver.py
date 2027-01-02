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

from car.blue_line import BlueLine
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

LEARN_FROM_M = 0.005  # driven in one step
LEARN_OVER_M = 2.0  # the offset is the average over about this distance
MOST_OFFSET_RAD = math.radians(3.0)

Motion = Callable[[], tuple[float, float, float]]  # forward, left and turned since the last call

HAND_OVER_M = 0.1  # more free way than the safety layer needs, so that it does not stop at once


class _LastReading:
    """The ring, read once in every step and then used by everything."""

    def __init__(self) -> None:
        self.values: Sequence[float | None] = ()

    def read(self) -> Sequence[float | None]:
        return self.values


class WheelOffset:
    """Learns how far the front wheels point to the left of where they were told to be.

    It compares how the car should have turned with how it did turn.
    """

    def __init__(self, car: CarConfig) -> None:
        self._car = car
        self._share = 1 - math.exp(-1 / car.control_rate_hz / car.steer_lag_s)
        self._wheel_rad = 0.0  # where the wheels should be
        self._driven_m = 0.0
        self.rad = 0.0

    def told(self, steering: float) -> None:
        self._wheel_rad += (steering * self._car.max_steer_rad - self._wheel_rad) * self._share

    def moved(self, forward_m: float, turned_rad: float) -> None:
        far = abs(forward_m)
        if far < LEARN_FROM_M:
            return
        really = math.atan(self._car.wheelbase_m * turned_rad / forward_m)
        self._driven_m = min(self._driven_m + far, LEARN_OVER_M)
        self.rad += (really - self._wheel_rad - self.rad) * far / self._driven_m
        self.rad = min(max(self.rad, -MOST_OFFSET_RAD), MOST_OFFSET_RAD)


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
        line: BlueLine | None = None,
    ) -> None:
        """With a `line`, the car leaves the road when it sees the line to the parking lot."""
        self._policy, self._road_finder = policy, road_finder
        self.line = line
        self.around = GoAround(around, ring, car, road_width_m)
        self.guard = ParkingGuard(1, guard, ring, car)
        self.safety = SafetyLayer(safety, 1 / car.control_rate_hz)
        self._ring = ring
        self._reading = _LastReading()
        self._offset = WheelOffset(car)
        self._max_steer_rad = car.max_steer_rad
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
        if self.line:
            self.line.moved(*driven)
        self._offset.moved(driven[0], driven[2])
        normal = self._policy(frame)
        if not valid:
            return self.safety.check(Command(normal.steering, 0.0), frame.t, None, clock())
        if not (math.isfinite(normal.steering) and math.isfinite(normal.speed)):
            return self.safety.check(normal, frame.t, self._ring.max_range_m, clock())
        smooth = self.guard.smooth(np.array(self._reading.values, dtype=float)[None])
        free = self._path.read(normal.steering, normal.speed < 0.0)
        allowed = free > self.safety.stopping_distance_m(normal.speed) + HAND_OVER_M
        wanted = self.around.command(self._road_finder(frame), smooth[0], normal, allowed)
        slowly = self.around.active
        on_line = self.line.command(frame.image, self.around.things) if self.line else None
        if on_line:
            wanted, slowly = on_line, True
        # The guard thinks in real wheel angles. The driving network does not know of the offset.
        offset = self._offset.rad / self._max_steer_rad
        real = wanted.steering if slowly else wanted.steering + offset
        steering, speed = self.guard.limit(smooth, np.array([real]), np.array([wanted.speed]))
        told = min(max(float(steering[0]) - offset, -1.0), 1.0)
        self._offset.told(told)
        wanted = Command(told, float(speed[0]))
        free = self._ring.max_range_m
        if not slowly:
            free = self._path.read(wanted.steering, self.safety.looks_backwards(wanted, clock()))
        return self.safety.check(wanted, frame.t, free, clock())
