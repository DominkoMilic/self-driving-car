"""The safety layer: checks every command, whatever policy it comes from.

It limits steering and speed, and decides when to stop. After an emergency stop it stays
stopped until a person calls `reset`.

Driving backwards follows the same rules, with the free distance behind the car. The car must
stand still before it may change direction, because a rolling car still needs the space on the
side that it came towards.

It runs in the same program as the policy, so it cannot help if that program hangs or
crashes. The real car needs a separate motor cut-off for that (PLAN.md, M11).
"""

import math
from collections import deque

from car.config import SafetyConfig
from car.interfaces import Command


class SafetyLayer:
    def __init__(self, config: SafetyConfig, control_period_s: float) -> None:
        self._config = config
        self._max_steering_change = config.max_steering_rate_per_s * control_period_s
        self.reset()

    def reset(self) -> None:
        """Allow driving again. Only a person may decide this."""
        self.stop_reason: str | None = None
        self._steering = 0.0
        self._distance_m: float | None = None  # last valid reading
        self._backwards = False  # the side on which that distance was measured
        self._invalid_readings = 0
        self._speeds: deque[tuple[float, float]] = deque()  # time, commanded speed

    @property
    def stopped(self) -> bool:
        return self.stop_reason is not None

    def stop(self, reason: str) -> None:
        """Emergency stop. The first reason is kept."""
        if self.stop_reason is None:
            self.stop_reason = reason

    def looks_backwards(self, command: Command, now_s: float) -> bool:
        """On which side the free distance is needed: where the car may still be rolling to."""
        self._forget_old_speeds(now_s)
        rolling = [speed for _, speed in self._speeds if speed != 0.0]
        return (rolling[-1] if rolling else command.speed) < 0.0

    def check(
        self, command: Command, frame_time_s: float, distance_m: float | None, now_s: float
    ) -> Command | None:
        """Return the command that is safe to send, or None for an emergency stop.

        `distance_m` must be measured on the side that `looks_backwards` gives.
        """
        if self.stopped:
            return None
        if not (math.isfinite(command.steering) and math.isfinite(command.speed)):
            return self.stop(f"invalid command {command}")
        age = now_s - frame_time_s
        if not 0.0 <= age <= self._config.max_frame_age_s:  # also true for NaN
            return self.stop(f"camera frame is {age:.2f} s old")
        backwards = self.looks_backwards(command, now_s)
        if backwards != self._backwards:
            self._backwards = backwards
            self._distance_m = None  # it belongs to the other side
        self._update_distance(distance_m)
        if self._invalid_readings >= self._config.max_invalid_readings:
            return self.stop(f"{self._invalid_readings} invalid distance readings in a row")

        safe = self._limit(command)
        if self._distance_m is not None:
            needed = self.stopping_distance_m(self._highest_recent_speed(safe.speed, now_s))
            if self._distance_m < needed:
                return self.stop(f"obstacle at {self._distance_m:.2f} m, {needed:.2f} m needed")
        self._steering = safe.steering
        return safe

    def stopping_distance_m(self, speed_mps: float) -> float:
        c = self._config
        return c.margin_m + speed_mps * c.delay_s + speed_mps**2 / (2 * c.braking_mps2)

    def _update_distance(self, distance_m: float | None) -> None:
        if distance_m is not None and math.isfinite(distance_m) and distance_m >= 0.0:
            self._distance_m = distance_m
            self._invalid_readings = 0
        else:
            self._invalid_readings += 1

    def _limit(self, command: Command) -> Command:
        steering = min(max(command.steering, -1.0), 1.0)
        change = min(
            max(steering - self._steering, -self._max_steering_change), self._max_steering_change
        )
        speed = min(max(command.speed, -self._config.max_reverse_mps), self._config.max_speed_mps)
        if self._distance_m is None:
            speed = 0.0  # wait for the first valid distance before driving
        if (speed < 0.0) != self._backwards:
            speed = 0.0  # stand still first
        return Command(self._steering + change, speed)

    def _highest_recent_speed(self, speed_mps: float, now_s: float) -> float:
        """The car has no speed sensor. It cannot be faster than what was recently asked for."""
        self._speeds.append((now_s, speed_mps))
        self._forget_old_speeds(now_s)
        return max(abs(speed) for _, speed in self._speeds)

    def _forget_old_speeds(self, now_s: float) -> None:
        while self._speeds and self._speeds[0][0] < now_s - self._config.speed_memory_s:
            self._speeds.popleft()
