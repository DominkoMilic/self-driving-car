"""The guard for parking: whatever the network wants, the car stops before it touches something.

The normal safety layer (car/safety.py) keeps 15 cm of distance and stops until a person resets it.
That is right on a road, but no car could park like that. This guard allows a small distance, and
the closer something is on the way, the slower the car may drive.

It works on many cars at once, because evolution drives thousands. A real car is a batch of one.
"""

import math
from collections import deque

import numpy as np

from car.config import CarConfig, DistanceRingConfig, ParkingGuardConfig
from car.surround import PLACES_PER_SLICE, ring_zones, slice_rad

STRAIGHT_RAD = 1e-3  # smaller wheel angles count as this one: a circle with a radius of 170 m
FAR_AWAY_M = 1e3
ROLLS_MPS = 0.02  # slower than this the car stands still
CLOSER_M = 0.002  # so much closer than now is closer
SMALL_STEP_M = 0.005  # to see whether a drive brings something closer


class ParkingGuard:
    def __init__(
        self,
        count: int,
        config: ParkingGuardConfig,
        ring: DistanceRingConfig,
        car: CarConfig,
        wheel_rad: np.ndarray | None = None,
        speed_mps: np.ndarray | None = None,
    ) -> None:
        """`wheel_rad` and `speed_mps`: if the cars do not start standing with straight wheels."""
        self._config, self._ring, self._car = config, ring, car
        zones = ring_zones(ring)
        half = slice_rad(ring) / 2
        angles = np.array([z.angle_rad for z in zones])[:, None]
        angles = angles + np.linspace(-half, half, PLACES_PER_SLICE)
        self._sensors = np.array([(z.forward_m, z.left_m) for z in zones])
        self._fan = np.stack([np.cos(angles), np.sin(angles)], axis=-1)
        self._smooth: np.ndarray | None = None
        # Where the front wheels should be by now, without a delay
        self._wheel = np.zeros(count) if wheel_rad is None else wheel_rad.copy()
        period = 1 / car.control_rate_hz
        self._wheel_share = 1 - math.exp(-period / car.steer_lag_s)
        late = round(config.command_delay_s * car.control_rate_hz)
        self._wheels = deque([self._wheel], maxlen=late + 1)
        # Near places of earlier readings, seen from the car. Those far away do not matter.
        self._memory = np.full((count, config.remember_times, len(zones), 2), FAR_AWAY_M)
        self._slot = np.zeros(count, dtype=int)
        self._driven_m = np.full(count, config.remember_every_m)  # since the last time
        self._told = self._wheel / car.max_steer_rad  # the last steering command
        # A new reading counts only partly, so the smooth value is this much behind
        behind = period * (1 - config.filter_share) / config.filter_share
        self._late_s = period + config.command_delay_s + behind
        # How fast the car should roll by now, without a delay. Maybe it is still as fast as before.
        self._rolls = np.zeros(count) if speed_mps is None else speed_mps.copy()
        self._rolling = deque([self._rolls], maxlen=late + 1)
        self._speed_share = 1 - math.exp(-period / car.speed_lag_s)

    def smooth(self, readings: np.ndarray) -> np.ndarray:
        """Distances with less noise. One row per car, one column per zone."""
        if self._smooth is None:
            self._smooth = readings.copy()
        stands = (np.abs(self._rolling).max(axis=0) < ROLLS_MPS)[:, None]
        share = np.where(stands, self._config.standing_share, self._config.filter_share)
        nothing = (readings >= self._ring.max_range_m) | (self._smooth >= self._ring.max_range_m)
        smooth = share * readings + (1 - share) * self._smooth
        self._smooth = np.where(nothing, readings, smooth)
        return self._smooth

    def moved(self, forward: np.ndarray, left: np.ndarray, turned: np.ndarray) -> None:
        """Tell how far every car has driven since the last reading, seen from where it was."""
        some = np.flatnonzero(
            (forward != 0) | (left != 0) | (turned != 0)
        )  # the others stand still
        memory = self._memory[some]
        cos, sin = np.cos(turned[some])[:, None, None], np.sin(turned[some])[:, None, None]
        x = memory[..., 0] - forward[some, None, None]
        y = memory[..., 1] - left[some, None, None]
        memory[..., 0], memory[..., 1] = x * cos + y * sin, y * cos - x * sin
        self._memory[some] = memory
        self._driven_m[some] += np.hypot(forward[some], left[some])

    def _remember(self, smooth: np.ndarray) -> None:
        """Of every zone, the place that is nearest to the body, if it is close."""
        due = np.flatnonzero(self._driven_m >= self._config.remember_every_m)
        if len(due) == 0:
            return
        places = self._sensors[None, :, None] + smooth[due][:, :, None, None] * self._fan[None]
        gaps = body_gaps_m(places[..., 0], places[..., 1], self._ring)
        nearest = gaps.argmin(axis=2)[:, :, None]
        close = np.take_along_axis(gaps, nearest, axis=2) <= self._config.remember_within_m
        place = np.take_along_axis(places, nearest[..., None], axis=2)[:, :, 0]
        self._memory[due, self._slot[due]] = np.where(close, place, FAR_AWAY_M)
        self._slot[due] = (self._slot[due] + 1) % self._config.remember_times
        self._driven_m[due] = 0.0

    def limit(
        self, smooth: np.ndarray, steering: np.ndarray, speed: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """The steering and speed that are safe. Never faster than the wanted `speed`.

        As long as the car rolls, it only gets a new steering if it could still stop with it.
        Otherwise it keeps the old one and stops: that way was free in the last check.
        """
        self._remember(smooth)
        steering = np.clip(steering, -1.0, 1.0)
        rolls = np.abs(self._rolling).max(axis=0)
        rolling = rolls > ROLLS_MPS
        onwards = np.where(rolling, np.sign(self._rolls), np.sign(speed))  # where it goes first
        fastest = np.maximum(rolls, np.abs(speed))
        safe_speed = self._fast_enough_to_stop(smooth, steering, onwards, fastest)
        hold = rolling & (safe_speed < rolls)
        turns_around = rolling & (speed != 0.0) & (np.sign(speed) != onwards)
        if turns_around.any():
            other = self._fast_enough_to_stop(
                smooth, steering, np.where(turns_around, np.sign(speed), 0.0), np.abs(speed)
            )
            safe_speed = np.where(turns_around, other, safe_speed)
            rolls = np.where(turns_around, 0.0, rolls)
        allowed = rolls + (safe_speed - rolls) / self._speed_share
        allowed = np.clip(allowed, 0.0, np.abs(speed))
        allowed = np.where(hold & ~turns_around, 0.0, allowed)
        allowed = np.where(allowed < self._config.slowest_mps, 0.0, np.sign(speed) * allowed)
        steering = np.where(hold, self._told, steering)
        self._expect(steering, allowed)
        return steering, allowed

    def _expect(self, steering: np.ndarray, speed: np.ndarray) -> None:
        """What the wheels and the motor do with these commands, if there is no delay."""
        wanted = steering * self._car.max_steer_rad
        self._told = steering
        self._wheel = self._wheel + (wanted - self._wheel) * self._wheel_share
        self._wheels.append(self._wheel)
        self._rolls = self._rolls + (speed - self._rolls) * self._speed_share
        self._rolling.append(self._rolls)

    def _fast_enough_to_stop(
        self, smooth: np.ndarray, steering: np.ndarray, way: np.ndarray, fastest: np.ndarray
    ) -> np.ndarray:
        """The fastest speed from which every car can still stop before it touches something.

        `way` is 1 for forwards, -1 for backwards and 0 for cars that do not matter.
        """
        stopping_s = (self._late_s + self._car.speed_lag_s) * self._config.speed_scale
        # Only what the car could reach while it stops matters
        reach = fastest * stopping_s + self._config.margin_m
        far = self._ring.half_width_m + self._ring.half_length_m  # from a sensor across the body
        cars, zones = np.nonzero((smooth < (reach + far)[:, None]) & (way != 0.0)[:, None])
        places = self._sensors[zones, None] + smooth[cars, zones, None, None] * self._fan[zones]
        cars = np.repeat(cars, PLACES_PER_SLICE)
        x, y = places.reshape(-1, 2).T
        old = np.nonzero((self._memory[..., 0] < FAR_AWAY_M / 2) & (way != 0.0)[:, None, None])
        cars = np.concatenate([cars, old[0]])
        x, y = (
            np.concatenate([x, self._memory[old][:, 0]]),
            np.concatenate([y, self._memory[old][:, 1]]),
        )
        near = body_gaps_m(x, y, self._ring) <= reach[cars]
        cars, x, y = cars[near], x[near], y[near]
        # The wheels are somewhere between all these angles
        angles = np.array([steering * self._car.max_steer_rad, *self._wheels])
        low = angles.min(axis=0) - self._config.steer_offset_rad
        high = angles.max(axis=0) + self._config.steer_offset_rad
        free = np.full(len(way), np.inf)
        for wheel in (low, (low + high) / 2, high):
            ways = free_paths_m(
                x, y, wheel[cars], way[cars] < 0, self._config.margin_m, self._ring, self._car
            )
            np.minimum.at(free, cars, ways)
        return free / stopping_s


def body_gaps_m(x: np.ndarray, y: np.ndarray, ring: DistanceRingConfig) -> np.ndarray:
    """Free space between the body and every point. Negative inside the body."""
    beyond_x = np.abs(x - ring.center_forward_m) - ring.half_length_m
    beyond_y = np.abs(y) - ring.half_width_m
    outside = np.hypot(np.maximum(beyond_x, 0.0), np.maximum(beyond_y, 0.0))
    return outside + np.minimum(np.maximum(beyond_x, beyond_y), 0.0)


def free_paths_m(
    x: np.ndarray,
    y: np.ndarray,
    wheel_rad: np.ndarray,
    backwards: np.ndarray,
    margin_m: float,
    ring: DistanceRingConfig,
    car: CarConfig,
) -> np.ndarray:
    """How far a car can drive on its curve until each point is `margin_m` from its body.

    Infinite if that never happens. A point that is already closer blocks the way if the drive
    brings it closer still, now or later. It may go away, or the car could never leave again.
    """
    ways = _ways_m(x, y, wheel_rad, backwards, margin_m, ring, car)
    close = np.flatnonzero(np.isnan(ways))
    some = x[close], y[close], wheel_rad[close], backwards[close]
    beyond_x = np.abs(some[0] - ring.center_forward_m) - ring.half_length_m
    beyond_y = np.abs(some[1]) - ring.half_width_m
    still_free = np.maximum(np.maximum(beyond_x, beyond_y) - CLOSER_M, 0.0)
    ways[close] = np.nan_to_num(_ways_m(*some, still_free, ring, car), nan=np.inf, posinf=np.inf)
    return ways


def _ways_m(
    x: np.ndarray,
    y: np.ndarray,
    wheel_rad: np.ndarray,
    backwards: np.ndarray,
    margin_m: float | np.ndarray,
    ring: DistanceRingConfig,
    car: CarConfig,
) -> np.ndarray:
    """Like `free_paths_m`, but NaN for a point that is already close and does not come closer."""
    small = np.abs(wheel_rad) < STRAIGHT_RAD
    wheel_rad = np.where(small, np.where(wheel_rad < 0, -STRAIGHT_RAD, STRAIGHT_RAD), wheel_rad)
    turning_y = car.wheelbase_m / np.tan(wheel_rad)  # the middle of the circle, beside the axle
    way = np.sign(wheel_rad) * np.where(backwards, -1.0, 1.0)  # 1: the car turns left
    rear = ring.center_forward_m - ring.half_length_m - margin_m
    front = ring.center_forward_m + ring.half_length_m + margin_m
    side = ring.half_width_m + margin_m

    # Seen from the car, every point moves on a circle around the turning point
    across = y - turning_y
    reach = np.hypot(x, across)
    start = np.arctan2(across, x)
    turn = np.full(x.shape, np.inf)
    with np.errstate(invalid="ignore"):  # no crossing gives NaN, which np.fmin skips
        for edge in (rear, front):
            other = np.sqrt(reach**2 - edge**2)
            for edge_across in (other, -other):
                inside = np.abs(edge_across + turning_y) <= side
                angle = (start - np.arctan2(edge_across, edge)) * way % (2 * math.pi)
                turn = np.fmin(turn, np.where(inside, angle, np.inf))
        for edge in (-side, side):
            edge_across = edge - turning_y
            other = np.sqrt(reach**2 - edge_across**2)
            for edge_x in (other, -other):
                inside = (rear <= edge_x) & (edge_x <= front)
                angle = (start - np.arctan2(edge_across, edge_x)) * way % (2 * math.pi)
                turn = np.fmin(turn, np.where(inside, angle, np.inf))
    free = turn * np.abs(turning_y)

    now = body_gaps_m(x, y, ring)
    after = start - way * SMALL_STEP_M / np.abs(turning_y)
    later = body_gaps_m(reach * np.cos(after), turning_y + reach * np.sin(after), ring)
    close = (np.abs(x - ring.center_forward_m) <= ring.half_length_m + margin_m) & (
        np.abs(y) <= side
    )
    return np.where(close, np.where(later < now - SMALL_STEP_M / 50, 0.0, np.nan), free)
