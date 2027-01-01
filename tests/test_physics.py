import math

import numpy as np
import pytest

from car.config import CONFIG_DIR, CarConfig, load_config
from car.interfaces import Command
from sim.physics import CarState, step

CONFIG = load_config(CarConfig, CONFIG_DIR / "car.yaml")
START = CarState(x_m=0.0, y_m=0.0, heading_rad=0.0)


def simulate(commands: list[Command], start: CarState = START) -> list[CarState]:
    states = [start]
    for cmd in commands:
        states.append(step(states[-1], cmd, CONFIG))
    return states


def fitted_radius(states: list[CarState]) -> float:
    """Least-squares circle through the car's path."""
    xy = np.array([(s.x_m, s.y_m) for s in states])
    design = np.column_stack((2 * xy, np.ones(len(xy))))
    cx, cy, c = np.linalg.lstsq(design, np.sum(xy**2, axis=1), rcond=None)[0]
    return math.sqrt(c + cx**2 + cy**2)


@pytest.mark.parametrize("steering", [-1.0, -0.5, -0.2, 0.2, 0.5, 1.0])
@pytest.mark.parametrize("speed", [0.3, 1.2, -0.3, -0.5])
def test_constant_steering_drives_a_circle(steering: float, speed: float) -> None:
    states = simulate([Command(steering, speed)] * 3000)[300:]  # skip the initial lag
    expected = CONFIG.wheelbase_m / math.tan(abs(steering) * CONFIG.max_steer_rad)
    assert fitted_radius(states) == pytest.approx(expected, rel=0.02)


def test_positive_steering_turns_left() -> None:
    left = simulate([Command(0.5, 1.0)] * 50)[-1]
    right = simulate([Command(-0.5, 1.0)] * 50)[-1]
    assert left.heading_rad > 0 and left.y_m > 0
    assert right.heading_rad < 0 and right.y_m < 0


def test_backwards_with_the_wheels_left_the_rear_goes_left() -> None:
    end = simulate([Command(0.5, -0.5)] * 50)[-1]
    assert end.x_m < 0 and end.y_m > 0
    assert end.heading_rad < 0  # so the front turns to the right


def test_zero_steering_drives_straight_along_the_heading() -> None:
    start = CarState(x_m=1.0, y_m=2.0, heading_rad=math.pi / 2)
    end = simulate([Command(0.0, 1.0)] * 200, start)[-1]
    assert end.x_m == pytest.approx(1.0)
    assert end.y_m > 3.0
    assert end.heading_rad == start.heading_rad


def test_lag_reaches_63_percent_after_one_time_constant() -> None:
    states = simulate([Command(1.0, 1.0)] * 100)
    steer = states[round(CONFIG.steer_lag_s / CONFIG.physics_step_s)].steer_rad
    speed = states[round(CONFIG.speed_lag_s / CONFIG.physics_step_s)].speed_mps
    assert steer / CONFIG.max_steer_rad == pytest.approx(1 - math.exp(-1), abs=0.03)
    assert speed == pytest.approx(1 - math.exp(-1), abs=0.03)


def test_commands_are_clamped_to_the_limits_of_the_car() -> None:
    assert simulate([Command(5.0, 9.0)] * 50) == simulate([Command(1.0, 1.2)] * 50)
    assert simulate([Command(1.0, -9.0)] * 50) == simulate([Command(1.0, -0.5)] * 50)


@pytest.mark.parametrize("bad", [math.nan, math.inf])
def test_non_finite_commands_are_rejected(bad: float) -> None:
    with pytest.raises(ValueError, match="not finite"):
        step(START, Command(bad, 1.0), CONFIG)
    with pytest.raises(ValueError, match="not finite"):
        step(START, Command(0.0, bad), CONFIG)
