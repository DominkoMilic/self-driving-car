import math
from collections import Counter

import numpy as np
import pytest

from car.config import CONFIG_DIR, CarConfig, DistanceRingConfig, ParkingConfig, load_config
from car.parking_way import choose_way, possible_ways
from ml.one_car import CAR_FILE, OneCar, mixed_lot
from sim.parking import WAYS, ParkingBatch, generate_lot, parked_the_other_way

PARKING = load_config(ParkingConfig, CONFIG_DIR / "parking.yaml")


@pytest.mark.parametrize(
    ("degrees", "way"),
    [(0, "sideways"), (45, "forwards"), (65, "forwards"), (90, "backwards"), (115, "backwards")],
)
def test_the_way_fits_the_space(degrees: float, way: str) -> None:
    assert choose_way(math.radians(degrees)) == way
    assert choose_way(math.radians(-degrees)) == way  # the same on the other side of the lane


def test_a_wish_is_followed_only_if_it_is_possible() -> None:
    assert choose_way(math.radians(90), "forwards") == "forwards"
    with pytest.raises(ValueError):
        choose_way(math.radians(45), "backwards")
    with pytest.raises(ValueError):
        choose_way(0.0, "forwards")


@pytest.mark.parametrize("way", WAYS)
def test_every_lot_can_be_parked_in_the_way_it_was_made_for(way: str) -> None:
    for seed in range(60):
        lot = generate_lot(seed, way, PARKING)
        angle = 0.0 if lot.kind == "beside" else lot.wanted.heading_rad * lot.side
        assert way in possible_ways(angle)


def test_the_other_way_round_is_the_same_place() -> None:
    lot = next(
        lot
        for lot in (generate_lot(seed, "forwards", PARKING) for seed in range(20))
        if lot.kind == "right angle"
    )
    other = parked_the_other_way(lot)
    car = load_config(CarConfig, CONFIG_DIR / "car.yaml")
    ring = load_config(DistanceRingConfig, CONFIG_DIR / "distance_ring.yaml")
    world = ParkingBatch([lot, other], car, ring, PARKING)
    world.x, world.y, world.heading = np.array([lot.goal, other.goal]).T
    assert world.in_space().all()
    assert math.cos(lot.goal[2] - other.goal[2]) == pytest.approx(-1)
    assert other.turn is not None and lot.turn is None
    back = parked_the_other_way(other)
    assert back.goal == pytest.approx(lot.goal) and back.turn is None


def test_mixed_lots_have_every_kind_and_way() -> None:
    lots = [mixed_lot(seed, PARKING) for seed in range(300)]
    pairs = Counter((lot.kind, lot.way) for lot in lots)
    assert set(pairs) == {
        ("beside", "sideways"),
        ("right angle", "backwards"),
        ("slanted", "forwards"),
        ("slanted", "backwards"),
    }
    assert min(pairs.values()) > 20


def test_the_finished_car_parks_in_every_kind_of_space() -> None:
    """Lots that were used for choosing the networks, so this is no measure of reliability."""
    seeds = list(range(11_000, 11_024))
    lots = [mixed_lot(seed, PARKING) for seed in seeds]
    runs = OneCar.load(CAR_FILE).park(lots, seeds)
    ends = Counter(run.end for run in runs)
    assert ends["hit"] == 0
    assert ends["parked"] >= 0.9 * (len(runs) - ends["refused"])
    assert {lot.way for lot, run in zip(lots, runs, strict=True) if run.end == "parked"} == set(
        WAYS
    )
