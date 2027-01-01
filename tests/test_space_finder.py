import math

import numpy as np
import pytest

from car.config import (
    CONFIG_DIR,
    CarConfig,
    DistanceRingConfig,
    ParkingConfig,
    ParkingErrorsConfig,
    SpaceFinderConfig,
    load_config,
)
from car.space_finder import SPACES, SpaceFinder, WantedSpaces
from sim.parking import (
    CAR_MIDDLE_M,
    SEEN_M,
    Lot,
    ParkingBatch,
    generate_lot,
    random_errors,
    told_spaces,
)

CAR = load_config(CarConfig, CONFIG_DIR / "car.yaml")
RING = load_config(DistanceRingConfig, CONFIG_DIR / "distance_ring.yaml")
PARKING = load_config(ParkingConfig, CONFIG_DIR / "parking.yaml")
ERRORS = load_config(ParkingErrorsConfig, CONFIG_DIR / "parking_errors.yaml")
FINDER = load_config(SpaceFinderConfig, CONFIG_DIR / "space_finder.yaml")


def drive_past(
    way: str, count: int = 60
) -> tuple[list[Lot], WantedSpaces, SpaceFinder, np.ndarray]:
    """All cars drive straight along the lane, past their spaces, and look with noisy sensors."""
    seeds = list(range(count))
    lots = [generate_lot(seed, way, PARKING) for seed in seeds]
    errors = random_errors(seeds, ERRORS)
    told = told_spaces(lots, errors)
    finder = SpaceFinder(told, FINDER, RING)
    world = ParkingBatch(lots, CAR, RING, PARKING, errors)
    rng = np.random.default_rng(0)
    every = np.ones(count, dtype=bool)
    world.y, world.heading = np.zeros(count), np.zeros(count)
    for x in np.arange(-1.0, 0.8, 0.03):
        world.x = np.full(count, x)
        readings = world.readings_of_all(every)
        readings += rng.normal(0, ERRORS.sensor_noise_m, readings.shape) * (readings < 2.0)
        finder.look(readings, world.x, world.y, world.heading, every)
    return lots, told, finder, errors.goal


@pytest.mark.parametrize("way", ["forwards", "backwards", "sideways"])
def test_looking_makes_the_wrong_place_much_better(way: str) -> None:
    lots, _, finder, wrong = drive_past(way)
    true = np.array([lot.goal for lot in lots])
    found = finder.found(true + wrong, CAR_MIDDLE_M)

    def middle(goal: np.ndarray) -> np.ndarray:
        ahead = np.stack([np.cos(goal[:, 2]), np.sin(goal[:, 2])], axis=1)
        return goal[:, :2] + CAR_MIDDLE_M * ahead

    before = np.linalg.norm(middle(true + wrong) - middle(true), axis=1)
    after = np.linalg.norm(middle(found) - middle(true), axis=1)
    assert np.mean(after) < 0.6 * np.mean(before)
    assert np.abs(found[:, 2] - true[:, 2]).mean() < 0.8 * np.abs(wrong[:, 2]).mean()


def test_the_gap_is_never_measured_longer_than_it_is() -> None:
    lots, told, finder, _ = drive_past("sideways")
    low, high = finder.gap()
    checked = 0
    for i, lot in enumerate(lots):
        beside = [b.x_m for b in lot.parked if np.sign(b.y_m) == lot.side]
        left = [x for x in beside if x < 0]
        right = [x for x in beside if x > 0]
        if not left or not right or math.isnan(low[i]) or math.isnan(high[i]):
            continue
        real = min(right) - max(left) - 2 * RING.half_length_m
        assert high[i] - low[i] <= real + 0.02
        checked += 1
    assert checked > 30


def test_without_looking_nothing_changes() -> None:
    lots = [generate_lot(seed, "backwards", PARKING) for seed in range(5)]
    errors = random_errors(list(range(5)), ERRORS)
    finder = SpaceFinder(told_spaces(lots, errors), FINDER, RING)
    told = np.array([lot.goal for lot in lots]) + errors.goal
    np.testing.assert_allclose(finder.found(told, CAR_MIDDLE_M), told)
    assert np.isnan(finder.gap()).all()


def test_a_place_that_the_car_looked_through_is_not_a_parked_car() -> None:
    lots, told, finder, _ = drive_past("sideways")
    empty = finder._empty()
    checked = 0
    for i, lot in enumerate(lots):
        row = [b for b in lot.parked if np.sign(b.y_m) == lot.side]
        taken = {round((b.x_m - lot.wanted.x_m) / told.pitch_m[i]) for b in row}
        assert empty[i, 4]  # the wanted space itself
        for space in (-1, 1):
            if space in taken:
                assert not empty[i, 4 + space]
                checked += 1
    assert checked > 30


def test_the_car_knows_how_many_parked_cars_it_has_measured() -> None:
    lots, _, finder, _ = drive_past("sideways")
    beside = np.array([sum(box.y_m * lot.side > 0 for box in lot.parked) for lot in lots])
    measured = finder.measured()
    assert np.all(measured <= beside)
    assert np.corrcoef(measured, beside)[0, 1] > 0.3
    nothing_seen = SpaceFinder(told_spaces(lots, random_errors([0] * 60, ERRORS)), FINDER, RING)
    assert np.all(nothing_seen.measured() == 0)


@pytest.mark.parametrize("way", ["forwards", "backwards", "sideways"])
def test_a_car_is_never_measured_in_an_empty_space(way: str) -> None:
    """Once, a sensor that saw nothing in its range was taken for a car at just that distance."""
    assert FINDER.range_m == SEEN_M
    lots, told, finder, _ = drive_past(way, 200)
    seen = finder._seen()
    for i, lot in enumerate(lots):
        full = {round(box.x_m / told.pitch_m[i]) for box in lot.parked if box.y_m * lot.side > 0}
        assert {int(k) - SPACES for k in np.flatnonzero(seen[i])} <= full
