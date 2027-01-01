"""Pure pursuit driver that follows the true centre line.

This is the expert: it reads the track directly, not a camera image, so it only
exists in the simulator. M5 records what it does and M6 teaches a network to copy
it from images alone.
"""

import math
from dataclasses import dataclass

from car.config import CarConfig
from car.interfaces import Command
from car.policy import speed_for_steering
from sim.physics import CarState
from sim.track import Track, TrackPosition

# Look-ahead grows with speed, between the two limits (PLAN.md section M4).
LOOKAHEAD_BASE_M = 0.3
LOOKAHEAD_PER_MPS = 0.3
MIN_LOOKAHEAD_M = 0.35
MAX_LOOKAHEAD_M = 0.9


def lookahead_m(speed_mps: float) -> float:
    """How far ahead to aim, in metres."""
    distance = LOOKAHEAD_BASE_M + LOOKAHEAD_PER_MPS * speed_mps
    return min(max(distance, MIN_LOOKAHEAD_M), MAX_LOOKAHEAD_M)


@dataclass(frozen=True)
class Expert:
    """Follows `track`, counter-clockwise when `direction` is 1, clockwise when -1."""

    track: Track
    car: CarConfig
    direction: int = 1

    def __post_init__(self) -> None:
        if self.direction not in (1, -1):
            raise ValueError(f"direction must be 1 or -1, not {self.direction}")

    def command(self, state: CarState, position: TrackPosition) -> Command:
        """Steer towards a point on the centre line ahead of the car."""
        distance = lookahead_m(state.speed_mps)
        target = self.track.pose_at(position.progress_m + self.direction * distance)
        steering = steering_towards(target[0], target[1], state, self.car)
        return Command(steering, speed_for_steering(steering, self.car.max_speed_mps))


@dataclass(frozen=True)
class ReverseDriver:
    """Drives backwards along the centre line. The car faces `direction`, as with `Expert`."""

    track: Track
    car: CarConfig
    direction: int = 1

    def command(self, state: CarState, position: TrackPosition) -> Command:
        """Steer so that the rear axle reaches a point on the centre line behind the car."""
        behind = position.progress_m - self.direction * MIN_LOOKAHEAD_M
        x, y, _ = self.track.pose_at(behind)
        return Command(steering_towards(x, y, state, self.car), -self.car.max_reverse_mps)


def steering_towards(x: float, y: float, state: CarState, car: CarConfig) -> float:
    """Steering for the curve through a place, which may be ahead of the car or behind it."""
    # Into the car frame: x forward, y left.
    dx, dy = x - state.x_m, y - state.y_m
    cos_h, sin_h = math.cos(state.heading_rad), math.sin(state.heading_rad)
    forward = dx * cos_h + dy * sin_h
    left = -dx * sin_h + dy * cos_h

    alpha = math.atan2(left, forward)  # positive = target is to the left
    reach = math.hypot(dx, dy)  # the car is off centre, so this is not the look-ahead
    angle = math.atan2(2 * car.wheelbase_m * math.sin(alpha), reach)
    return min(max(angle / car.max_steer_rad, -1.0), 1.0)
