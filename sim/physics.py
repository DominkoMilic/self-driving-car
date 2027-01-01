"""Kinematic bicycle model with first-order lag on steering and speed."""

import math
from dataclasses import dataclass

from car.config import CarConfig
from car.interfaces import Command


@dataclass(frozen=True)
class CarState:
    x_m: float  # rear axle centre, world frame
    y_m: float
    heading_rad: float  # counter-clockwise from +x, not wrapped
    steer_rad: float = 0.0  # actual front wheel angle, positive = left
    speed_mps: float = 0.0


def step(state: CarState, cmd: Command, config: CarConfig) -> CarState:
    """Advance the car by one physics step. Commands beyond the car's limits are clamped."""
    if not (math.isfinite(cmd.steering) and math.isfinite(cmd.speed)):
        raise ValueError(f"command is not finite: {cmd}")
    dt = config.physics_step_s
    target_steer = min(max(cmd.steering, -1.0), 1.0) * config.max_steer_rad
    target_speed = min(max(cmd.speed, -config.max_reverse_mps), config.max_speed_mps)

    steer = state.steer_rad + (target_steer - state.steer_rad) * dt / config.steer_lag_s
    speed = state.speed_mps + (target_speed - state.speed_mps) * dt / config.speed_lag_s
    return CarState(
        x_m=state.x_m + speed * math.cos(state.heading_rad) * dt,
        y_m=state.y_m + speed * math.sin(state.heading_rad) * dt,
        heading_rad=state.heading_rad + speed / config.wheelbase_m * math.tan(steer) * dt,
        steer_rad=steer,
        speed_mps=speed,
    )
