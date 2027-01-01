import dataclasses
import math

import numpy as np
import pytest

from car.config import CONFIG_DIR, CarConfig, DistanceRingConfig, load_config
from car.surround import (
    PathSensor,
    free_path_m,
    free_space_m,
    ring_zones,
    slice_rad,
    warning_level,
)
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
    assert len(zones) == RING.sensors * RING.zones == 96
    assert max(z.forward_m for z in zones) == pytest.approx(CAR_FRONT_M)
    assert min(z.forward_m for z in zones) == pytest.approx(CAR_REAR_M)
    assert max(z.left_m for z in zones) == pytest.approx(CAR_HALF_WIDTH_M)
    assert min(z.left_m for z in zones) == pytest.approx(-CAR_HALF_WIDTH_M)


def test_neighbouring_sensors_overlap_by_half() -> None:
    zones = ring_zones(RING)
    half = slice_rad(RING) / 2
    for i in range(RING.sensors):
        own = [z.angle_rad for z in zones[i * RING.zones : (i + 1) * RING.zones]]
        middle = math.radians(30 * i)
        assert min(own) - half == pytest.approx(middle - math.radians(30))
        assert max(own) + half == pytest.approx(middle + math.radians(30))


def placed_at_gap(degrees: float, gap: float, radius: float) -> Obstacle:
    """An obstacle in a direction from the middle of the car, with a free space to the body."""
    angle = math.radians(degrees)
    near, far = 0.0, 3.0
    while far - near > 1e-6:
        middle = (near + far) / 2
        place = placed(0.085 + middle * math.cos(angle), middle * math.sin(angle))
        obstacle = dataclasses.replace(place, radius_m=radius)
        if gap_m(obstacle, STATE) < gap:
            near = middle
        else:
            far = middle
    return obstacle


@pytest.mark.parametrize("gap", [0.05, 0.10, 0.50, 1.00])
def test_a_2_cm_object_is_seen_in_all_360_directions(gap: float) -> None:
    for degrees in range(360):
        assert min(ring(placed_at_gap(degrees, gap, 0.01)).read()) < RING.max_range_m, degrees


def nearest_space(obstacle: Obstacle) -> float:
    return min(s for s in free_space_m(ring(obstacle).read(), RING) if s is not None)


def test_free_space_is_measured_from_the_body() -> None:
    rng = np.random.default_rng(0)
    for _ in range(1000):
        gap = rng.uniform(0.0, 0.5)
        error = nearest_space(placed_at_gap(rng.uniform(0, 360), gap, 0.08)) - gap
        assert -0.05 <= error <= 0.01


def test_known_blind_spot_for_thin_objects_at_the_corners() -> None:
    """A 2 cm object that nearly touches a front corner can be missed. See docs/LOG.md."""
    assert nearest_space(placed_at_gap(12, 0.01, 0.01)) == RING.max_range_m
    assert nearest_space(placed_at_gap(12, 0.01, 0.04)) == pytest.approx(0.01, abs=0.01)


def test_the_sensor_on_the_side_of_the_obstacle_reports_it() -> None:
    for sensor in range(RING.sensors):
        spaces = free_space_m(ring(placed_at_gap(30 * sensor, 0.2, 0.08)).read(), RING)
        assert spaces[sensor] == pytest.approx(0.2, abs=0.03)
        assert spaces[(sensor + 6) % RING.sensors] == RING.max_range_m


def test_a_broken_sensor_reports_no_free_space() -> None:
    readings: list[float | None] = [RING.max_range_m] * (RING.sensors * RING.zones)
    readings[2 * RING.zones + 1] = None
    spaces = free_space_m(readings, RING)
    assert spaces[2] is None
    assert all(s == RING.max_range_m for i, s in enumerate(spaces) if i != 2)


def test_warning_levels_rise_when_closer() -> None:
    gaps = (0.51, 0.50, 0.30, 0.20, 0.10, 0.08, 0.0)
    assert [warning_level(g, RING) for g in gaps] == [0, 1, 2, 3, 4, 5, 5]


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
