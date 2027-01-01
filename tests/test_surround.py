import math

import numpy as np
import pytest

from car.config import CONFIG_DIR, CarConfig, DistanceRingConfig, load_config
from car.surround import PathSensor, free_path_m, ring_zones, slice_rad
from sim.obstacles import (
    CAR_FRONT_M,
    CAR_HALF_WIDTH_M,
    CAR_REAR_M,
    Obstacle,
    RingSensor,
    gap_m,
    in_car_frame,
)
from sim.physics import CarState

CAR = load_config(CarConfig, CONFIG_DIR / "car.yaml")
RING = load_config(DistanceRingConfig, CONFIG_DIR / "distance_ring.yaml")
STATE = CarState(1.2, -0.7, 2.0)


def placed(forward: float, left: float) -> Obstacle:
    """An obstacle at a place relative to the car."""
    cos, sin = math.cos(STATE.heading_rad), math.sin(STATE.heading_rad)
    return Obstacle(STATE.x_m + forward * cos - left * sin, STATE.y_m + forward * sin + left * cos)


def ring(*obstacles: Obstacle) -> RingSensor:
    return RingSensor(RING, obstacles, lambda: STATE)


def path(*obstacles: Obstacle) -> PathSensor:
    return PathSensor(ring(*obstacles), RING, CAR)


class FixedRing:
    def __init__(self, readings: list[float | None]) -> None:
        self.readings = readings

    def read(self) -> list[float | None]:
        return self.readings


def test_the_ring_touches_the_body_of_the_car() -> None:
    zones = ring_zones(RING)
    assert len(zones) == RING.sensors * RING.zones == 48
    assert max(z.forward_m for z in zones) == pytest.approx(CAR_FRONT_M)
    assert min(z.forward_m for z in zones) == pytest.approx(CAR_REAR_M)
    assert max(z.left_m for z in zones) == pytest.approx(CAR_HALF_WIDTH_M)
    assert min(z.left_m for z in zones) == pytest.approx(-CAR_HALF_WIDTH_M)


def test_the_slices_cover_the_whole_circle_once() -> None:
    angles = np.array([z.angle_rad for z in ring_zones(RING)])
    assert np.diff(angles) == pytest.approx(slice_rad(RING))
    assert len(angles) * slice_rad(RING) == pytest.approx(2 * math.pi)


@pytest.mark.parametrize("degrees", range(0, 360, 10))
def test_an_obstacle_is_seen_in_every_direction(degrees: int) -> None:
    """The nearest reading is the real gap, and it comes from the side of the obstacle."""
    angle = math.radians(degrees)
    obstacle = placed(0.085 + 0.6 * math.cos(angle), 0.6 * math.sin(angle))
    readings = ring(obstacle).read()
    nearest = int(np.argmin(readings))
    # The corners of the body stick out of the ellipse, so there is up to 6 cm less space
    assert -0.005 < readings[nearest] - gap_m(obstacle, STATE) < 0.06
    turn = ring_zones(RING)[nearest].angle_rad - angle
    assert abs(math.atan2(math.sin(turn), math.cos(turn))) < math.radians(25)


def first_contact_m(x: float, y: float, wheel_rad: float) -> float | None:
    """Drive the curve in steps of 1 mm until the body, with its clearance, holds the point."""
    side = CAR_HALF_WIDTH_M + RING.clearance_m
    curve = math.tan(wheel_rad) / CAR.wheelbase_m
    for distance in np.arange(0.0, 1.2, 0.001):
        turn = curve * distance
        straight = abs(curve) < 1e-9
        px = distance if straight else math.sin(turn) / curve
        py = 0.0 if straight else (1 - math.cos(turn)) / curve
        forward, left = in_car_frame(Obstacle(x, y), px, py, turn)
        if 0.0 <= forward <= CAR_FRONT_M and abs(left) <= side:
            return float(distance)
    return None


@pytest.mark.parametrize("steering", [0.0, 0.2, -0.2, 0.6, -0.6, 1.0, -1.0])
def test_free_path_matches_driving_the_curve(steering: float) -> None:
    wheel_rad = steering * CAR.max_steer_rad
    rng = np.random.default_rng(0)
    hits = 0
    for _ in range(60):
        x, y = rng.uniform(CAR_FRONT_M + 0.01, 0.9), rng.uniform(-0.5, 0.5)
        expected = first_contact_m(x, y, wheel_rad)
        actual = free_path_m(x, y, wheel_rad, CAR.wheelbase_m, RING)
        if expected is None:
            # The edge of the swept road may be met within the step size
            assert actual is None or actual > 1.19 or first_contact_m(x, y * 1.01, wheel_rad)
        else:
            hits += 1
            assert actual == pytest.approx(expected, abs=0.01)
    assert hits >= 5


@pytest.mark.parametrize("side", [1, -1])
def test_only_what_is_on_the_path_counts(side: int) -> None:
    ahead = placed(1.0, 0.0)
    in_the_bend = placed(0.75, side * 0.42)
    assert path(ahead).read(0.0) == pytest.approx(1.0 - 0.08 - CAR_FRONT_M, abs=0.03)
    assert path(ahead).read(side * 0.9) == RING.max_range_m  # steers around it
    assert path(in_the_bend).read(0.0) == RING.max_range_m  # drives past it
    assert path(in_the_bend).read(side * 0.6) < 0.7  # drives into it
    assert path(in_the_bend).read(-side * 0.6) == RING.max_range_m
    assert path(placed(-0.5, 0.0)).read(0.0) == RING.max_range_m  # behind
    assert path().read(0.0) == RING.max_range_m


def test_any_invalid_reading_makes_the_result_invalid() -> None:
    good = [RING.max_range_m] * (RING.sensors * RING.zones)
    assert PathSensor(FixedRing(good), RING, CAR).read(0.0) == RING.max_range_m
    for bad in (None, math.nan, math.inf, -0.1):
        readings = [*good[:7], bad, *good[8:]]
        assert PathSensor(FixedRing(readings), RING, CAR).read(0.0) is None
    assert PathSensor(FixedRing(good[:-1]), RING, CAR).read(0.0) is None
