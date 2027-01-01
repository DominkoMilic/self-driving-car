import numpy as np
import pytest

from car.config import (
    CONFIG_DIR,
    EvolveParkingConfig,
    ParkingConfig,
    ParkingErrorsConfig,
    ParkingGuardConfig,
    load_config,
)
from car.second_try import SecondTry
from ml.park import park_all, weight_count
from sim.parking import generate_lot, random_errors

HIDDEN = load_config(EvolveParkingConfig, CONFIG_DIR / "evolve_parking.yaml").hidden
PARKING = load_config(ParkingConfig, CONFIG_DIR / "parking.yaml")
GUARD = load_config(ParkingGuardConfig, CONFIG_DIR / "parking_guard.yaml")
ERRORS = load_config(ParkingErrorsConfig, CONFIG_DIR / "parking_errors.yaml")


def test_the_way_back_is_the_same_commands_in_the_opposite_order() -> None:
    again = SecondTry(2, 10)
    everyone = np.array([True, True])
    for steering, speed in ((0.1, 0.4), (0.2, 0.3), (0.5, 0.0), (0.3, -0.2)):
        again.remember(np.full(2, steering), np.full(2, speed), everyone)
    again.start(np.array([True, False]))
    wanted = np.array([0.9, 0.9]), np.array([0.25, 0.25])
    back = [again.commands(*wanted) for _ in range(4)]
    assert [s[0] for s, _ in back[:3]] == [0.3, 0.2, 0.1]  # standing still is left out
    assert [v[0] for _, v in back] == [0.2, -0.3, -0.4, 0.0]
    assert all(s[1] == 0.9 and v[1] == 0.25 for s, v in back)  # this car is not going back
    assert again.arrived(everyone).tolist() == [True, False]
    assert not again.going_back.any()


def test_a_car_that_is_stuck_drives_back_to_where_it_began() -> None:
    """Cars with random networks. Many get stuck in front of something."""
    lots = [generate_lot(seed, "forwards", PARKING) for seed in range(40)]
    weights = np.random.default_rng(8).normal(0, 0.6, (len(lots), weight_count(HIDDEN)))
    once = park_all(weights, lots, HIDDEN, guard=GUARD)
    twice = park_all(weights, lots, HIDDEN, guard=GUARD, tries=2)
    checked = 0
    for first, run in zip(once, twice, strict=True):
        if first.end != "stuck" or run.tries != 2:
            continue
        n = len(first.x)
        gone = np.hypot(first.x - first.x[0], first.y - first.y[0]).max()
        if gone < 0.3:
            continue  # it hardly moved at all
        nearest = np.hypot(run.x[n:] - run.x[0], run.y[n:] - run.y[0]).min()
        assert nearest < 0.25 * gone
        checked += 1
    assert checked >= 5


@pytest.mark.parametrize("way", ["forwards", "sideways"])
def test_going_back_touches_nothing(way: str) -> None:
    seeds = list(range(200, 260))
    lots = [generate_lot(seed, way, PARKING) for seed in seeds]
    weights = np.random.default_rng(8).normal(0, 0.6, (len(lots), weight_count(HIDDEN)))
    wrong = random_errors(seeds, ERRORS)
    runs = park_all(weights, lots, HIDDEN, errors=wrong, guard=GUARD, tries=3)
    assert sum(run.tries > 1 for run in runs) > 10
    assert all(run.end != "hit" for run in runs)
