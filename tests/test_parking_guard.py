import math

import numpy as np
import pytest

from car.config import (
    CONFIG_DIR,
    CarConfig,
    DistanceRingConfig,
    ParkingGuardConfig,
    load_config,
)
from car.parking_guard import ParkingGuard, body_gaps_m, free_paths_m

CAR = load_config(CarConfig, CONFIG_DIR / "car.yaml")
RING = load_config(DistanceRingConfig, CONFIG_DIR / "distance_ring.yaml")
GUARD = load_config(ParkingGuardConfig, CONFIG_DIR / "parking_guard.yaml")
ZONES = RING.sensors * RING.zones
NOTHING = np.full((1, ZONES), RING.max_range_m)


def one(value: float) -> np.ndarray:
    return np.array([value])


def free(x: float, y: float, wheel: float = 0.0, backwards: bool = False) -> float:
    way = free_paths_m(one(x), one(y), one(wheel), np.array([backwards]), 0.01, RING, CAR)
    return float(way[0])


def limit(readings: np.ndarray, speed: float, steering: float = 0.0) -> float:
    guard = ParkingGuard(1, GUARD, RING, CAR)
    return float(guard.limit(guard.smooth(readings), one(steering), one(speed))[1][0])


def test_the_free_way_is_the_same_as_driving_in_tiny_steps() -> None:
    rng = np.random.default_rng(0)
    checked = 0
    for _ in range(1000):
        x, y = rng.uniform(-0.4, 0.6), rng.uniform(-0.4, 0.4)
        wheel, sign = rng.uniform(-CAR.max_steer_rad, CAR.max_steer_rad), rng.choice([-1, 1])
        driven = np.linspace(0, 1.0, 10_001)
        turn = sign * driven * math.tan(wheel) / CAR.wheelbase_m
        radius = CAR.wheelbase_m / math.tan(wheel)
        dx, dy = x - radius * np.sin(turn), y - radius * (1 - np.cos(turn))
        seen_x, seen_y = (
            dx * np.cos(turn) + dy * np.sin(turn),
            -dx * np.sin(turn) + dy * np.cos(turn),
        )
        beyond_x = np.abs(seen_x - RING.center_forward_m) - RING.half_length_m - 0.01
        beyond_y = np.abs(seen_y) - RING.half_width_m - 0.01
        inside = np.maximum(beyond_x, beyond_y) <= 0
        if inside[0]:
            continue
        result = free(x, y, wheel, sign < 0)
        if inside.any():
            assert result == pytest.approx(driven[inside.argmax()], abs=3e-4)
            checked += 1
        else:
            assert result > 0.999
    assert checked > 50


def test_something_very_close_only_blocks_the_way_towards_it() -> None:
    front = RING.center_forward_m + RING.half_length_m
    assert free(front + 0.005, 0.0) == 0.0
    assert free(front + 0.005, 0.0, backwards=True) > 5.0  # only after a huge circle
    beside = RING.half_width_m + 0.005
    assert free(0.08, beside) > 5.0  # drives along it
    assert free(0.15, beside, wheel=0.3) == 0.0
    assert free(front - 0.005, 0.0, backwards=True) == math.inf  # noise puts it inside the body


def test_gaps_are_negative_inside_the_body() -> None:
    gaps = body_gaps_m(np.array([0.085, 0.25]), np.array([0.0, 0.0]), RING)
    assert gaps == pytest.approx([-0.08, 0.03])


def test_something_close_still_counts_if_the_car_swings_back_into_it() -> None:
    """Beside the rear, a little too close: driving backwards in a curve touches it later."""
    ways = [
        free(x, RING.half_width_m + 0.008, wheel, True)
        for x in np.linspace(-0.05, 0.2, 26)
        for wheel in np.linspace(-0.4, 0.4, 17)
    ]
    assert any(0 < way < 0.3 for way in ways)


def test_an_empty_lot_changes_nothing() -> None:
    assert limit(NOTHING, 0.4) == 0.4
    assert limit(NOTHING, -0.4, steering=1.0) == -0.4


def test_the_closer_something_is_the_slower_the_car() -> None:
    speeds = []
    for distance in (0.5, 0.05, 0.02, 0.015, 0.005):
        readings = NOTHING.copy()
        readings[0, : RING.zones] = distance  # the first sensor looks ahead
        speeds.append(limit(readings, 0.4))
        assert limit(readings, -0.4) == -0.4
    assert speeds[0] == 0.4
    assert speeds == sorted(speeds, reverse=True)
    assert speeds[-1] == 0.0


@pytest.mark.parametrize("delay", [0, 1, 2, 3])
@pytest.mark.parametrize("scale", [0.85, 1.0, 1.15])
def test_the_car_stops_before_a_wall(delay: int, scale: float) -> None:
    """Drives straight at it, at full speed, with a motor that reacts late and is too strong."""
    guard = ParkingGuard(1, GUARD, RING, CAR)
    wall, rolls, sent = 0.8, 0.0, [0.0] * (delay + 1)
    for _ in range(200):
        readings = NOTHING.copy()
        readings[0, : RING.zones] = wall
        sent = [float(guard.limit(guard.smooth(readings), one(0.0), one(0.4))[1][0]), *sent[:-1]]
        before = wall
        for _ in range(5):
            rolls += (sent[delay] * scale - rolls) * 0.01 / CAR.speed_lag_s
            wall -= rolls * 0.01
        guard.moved(one(before - wall), one(0.0), one(0.0))
    assert 0.005 < wall < 0.05
    assert abs(rolls) < 0.04


def test_readings_are_smoothed_but_something_new_counts_at_once() -> None:
    guard = ParkingGuard(1, GUARD, RING, CAR)
    guard.smooth(NOTHING)
    assert guard.smooth(np.full((1, ZONES), 0.5))[0, 0] == 0.5
    share = GUARD.filter_share
    assert guard.smooth(np.full((1, ZONES), 0.3))[0, 0] == pytest.approx(0.5 - 0.2 * share)


def test_a_larger_margin_never_leaves_a_longer_way() -> None:
    """For places that are not yet inside the larger margin."""
    rng = np.random.default_rng(1)
    x, y = rng.uniform(-0.5, 0.7, 2000), rng.uniform(-0.5, 0.5, 2000)
    far = body_gaps_m(x, y, RING) > 0.03 * math.sqrt(2)
    x, y = x[far], y[far]
    wheel, backwards = rng.uniform(-0.4, 0.4, len(x)), rng.random(len(x)) < 0.5
    narrow, wide = (free_paths_m(x, y, wheel, backwards, m, RING, CAR) for m in (0.01, 0.03))
    assert (wide <= narrow).all()
    assert (wide < narrow).any()


def test_something_close_is_remembered_when_no_sensor_sees_it_any_more() -> None:
    guard = ParkingGuard(1, GUARD, RING, CAR)
    zero = one(0.0)
    readings = NOTHING.copy()
    readings[0, : RING.zones] = 0.04  # the first sensor looks ahead
    guard.limit(guard.smooth(readings), zero, one(-0.4))
    guard.moved(one(0.03), zero, zero)
    empty = guard.smooth(NOTHING)
    assert guard.limit(empty, zero, one(0.4))[1][0] == 0.0
    guard.moved(one(-0.5), zero, zero)  # far away again
    assert guard.limit(empty, zero, one(0.4))[1][0] > 0.3


def test_wheels_that_still_turn_are_checked_too() -> None:
    readings = NOTHING.copy()
    readings[0, 2 * RING.zones : 3 * RING.zones] = 0.08  # ahead on the left
    straight, turning = (ParkingGuard(1, GUARD, RING, CAR) for _ in range(2))
    for _ in range(10):
        straight.limit(NOTHING, one(0.0), one(0.4))
        turning.limit(NOTHING, one(1.0), one(0.4))
    free_way, blocked = (g.limit(readings, one(0.0), one(0.4))[1][0] for g in (straight, turning))
    assert blocked < free_way
