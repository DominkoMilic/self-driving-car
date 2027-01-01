import dataclasses
from pathlib import Path

import numpy as np
import pytest

from car.config import (
    CONFIG_DIR,
    CarConfig,
    DistanceRingConfig,
    EvolveParkingConfig,
    ParkingConfig,
    ParkingErrorsConfig,
    ParkingGuardConfig,
    SpaceFinderConfig,
    load_config,
)
from ml.evaluate_parking import CHOICE_LOTS, FINAL_LOTS, VALIDATION_LOTS
from ml.evolve_parking import (
    TRAINING_LOTS,
    Evolution,
    HardLots,
    evolve,
    harder,
    lots_for,
    whole_ways,
)
from ml.park import (
    DEAD_ZONE_MPS,
    INPUTS,
    ParkingRun,
    commands,
    distance_to_goal,
    one_network,
    park_all,
    score,
    way_left_m,
    weight_count,
)
from sim.parking import Lot, ParkingBatch, generate_lot, random_errors

CONFIG = load_config(EvolveParkingConfig, CONFIG_DIR / "evolve_parking.yaml")
PARKING = load_config(ParkingConfig, CONFIG_DIR / "parking.yaml")
ERRORS = load_config(ParkingErrorsConfig, CONFIG_DIR / "parking_errors.yaml")
GUARD = load_config(ParkingGuardConfig, CONFIG_DIR / "parking_guard.yaml")
FINDER = load_config(SpaceFinderConfig, CONFIG_DIR / "space_finder.yaml")
LIMIT_S = PARKING.time_limit_s


def cars(count: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).normal(0, 0.5, (count, weight_count(CONFIG.hidden)))


def mirrored(lot: Lot) -> Lot:
    def flip(box):
        return dataclasses.replace(box, y_m=-box.y_m, heading_rad=-box.heading_rad)

    return dataclasses.replace(
        lot,
        spaces=[flip(b) for b in lot.spaces],
        parked=[flip(b) for b in lot.parked],
        wanted=flip(lot.wanted),
        start=(lot.start[0], -lot.start[1], -lot.start[2]),
        goal=(lot.goal[0], -lot.goal[1], -lot.goal[2]),
        side=-lot.side,
    )


def test_left_and_right_spaces_are_driven_as_mirror_images() -> None:
    some = [generate_lot(seed, "forwards", PARKING) for seed in range(12)]
    a = park_all(cars(12), some, CONFIG.hidden)
    b = park_all(cars(12), [mirrored(lot) for lot in some], CONFIG.hidden)
    for one, other in zip(a, b, strict=True):
        assert one.end == other.end
        n = min(len(one.x), 100)
        np.testing.assert_allclose(one.x[:n], other.x[:n], atol=1e-3)
        np.testing.assert_allclose(one.y[:n], -other.y[:n], atol=1e-3)


def test_a_drive_does_not_depend_on_the_cars_next_to_it() -> None:
    some = [generate_lot(seed, "forwards", PARKING) for seed in range(6)]
    together = park_all(cars(6), some, CONFIG.hidden)
    for i in range(6):
        alone = park_all(cars(6)[i : i + 1], some[i : i + 1], CONFIG.hidden)[0]
        assert alone.end == together[i].end
        np.testing.assert_allclose(alone.x, together[i].x, atol=1e-6)


def test_commands_stay_in_their_limits_and_small_speeds_mean_standing() -> None:
    inputs = np.random.default_rng(1).normal(0, 1, (500, INPUTS))
    steering, speed = commands(cars(500), inputs, CONFIG.hidden, np.arange(500) % 2 == 0)
    assert np.abs(steering).max() <= 1 and np.abs(speed).max() <= 0.4
    assert (speed < 0).any() and (speed > 0).any()
    assert np.abs(speed[speed != 0]).min() >= DEAD_ZONE_MPS


def test_distance_to_goal_counts_place_and_direction() -> None:
    assert distance_to_goal((0, 0, 0), 0.5) == 0
    assert distance_to_goal((0.3, 0.4, -1.0)) == pytest.approx(0.5)
    assert distance_to_goal((0.3, 0.4, -1.0), 0.5) == pytest.approx(1.0)


def run(end: str, left: float, time_s: float = 10.0) -> ParkingRun:
    nothing = np.zeros(1)
    return ParkingRun(end, time_s, (1.0, 0.0, 0.0), (left, 0.0, 0.0), *(nothing,) * 5)


def test_score_rewards_what_we_want() -> None:
    def points(*args) -> float:
        return score(run(*args), CONFIG, LIMIT_S)

    assert points("parked", 0.0, 0.0) == pytest.approx(100.0)
    assert points("parked", 0.02) > points("time limit", 0.02) > points("hit", 0.02)
    assert points("parked", 0.02, 5.0) > points("parked", 0.02, 15.0)
    assert points("time limit", 0.1) > points("time limit", 0.3)
    crooked = dataclasses.replace(run("stuck", 0.02), last_goal=(0.02, 0.0, 0.7))
    assert score(crooked, CONFIG, LIMIT_S) < points("stuck", 0.02) - 20
    assert points("time limit", 1.0) < 1 and points("time limit", 5.0) < 1  # not moving, or away


def test_driving_past_the_space_is_progress_for_parking_backwards() -> None:
    lot = next(
        lot
        for seed in range(20)
        if (lot := generate_lot(seed, "backwards", PARKING)).kind == "right angle"
    )

    def goal_from(x: float) -> tuple[float, float, float]:
        turn = np.remainder(lot.goal[2] + np.pi, 2 * np.pi) - np.pi
        return (lot.goal[0] - x, lot.goal[1], float(turn))

    start = goal_from(lot.start[0])
    past = dataclasses.replace(run("stuck", 0), first_goal=start, last_goal=goal_from(0.4))
    before = dataclasses.replace(past, last_goal=goal_from(0.0))
    assert score(past, CONFIG, LIMIT_S) > score(before, CONFIG, LIMIT_S)
    straight = dataclasses.replace(CONFIG, curve_m=0.0)
    assert score(past, straight, LIMIT_S) < score(before, straight, LIMIT_S)


def test_evolution_never_uses_test_lots() -> None:
    assert lots_for(5, "forwards", CONFIG) == lots_for(5, "forwards", CONFIG)
    seeds = {s for g in range(CONFIG.generations) for s in lots_for(g, "forwards", CONFIG)}
    assert max(seeds) < TRAINING_LOTS <= min(CHOICE_LOTS)
    assert not set(CHOICE_LOTS) & set(VALIDATION_LOTS) and not set(VALIDATION_LOTS) & set(
        FINAL_LOTS
    )


def test_every_generation_has_as_many_right_angle_as_slanted_spaces() -> None:
    for generation in range(10):
        kinds = [
            generate_lot(seed, "forwards", PARKING).kind
            for seed in lots_for(generation, "forwards", CONFIG)
        ]
        half = CONFIG.lots_per_generation / 2
        assert kinds.count("slanted") == kinds.count("right angle") == half
    assert len(set(lots_for(0, "sideways", CONFIG))) == CONFIG.lots_per_generation


def test_evolution_finds_hidden_weights() -> None:
    """A problem with a known answer: the score is the distance from some secret weights."""
    evolution = Evolution(CONFIG)
    secret = np.random.default_rng(5).normal(0, 1, len(evolution.middle))
    for generation in range(150):
        population = evolution.population(generation)
        evolution.learn(population, -np.linalg.norm(population - secret, axis=1), generation)
    assert np.linalg.norm(evolution.middle - secret) < 0.05 * np.linalg.norm(secret)


def test_a_small_evolution_runs_and_is_repeatable(tmp_path: Path) -> None:
    small = dataclasses.replace(CONFIG, population=12, generations=2, lots_per_generation=2)
    a = evolve(small, "forwards", tmp_path / "a")
    b = evolve(small, "forwards", tmp_path / "b")
    assert [s["best"] for s in a] == [s["best"] for s in b]
    assert a[0]["difficulty"] == a[1]["difficulty"] == 0  # random cars cannot park yet
    weights = np.load(tmp_path / "a" / "best.npz")["weights"]
    assert weights.shape == (2, weight_count(CONFIG.hidden))


def test_a_continued_evolution_ends_like_one_without_a_break(tmp_path: Path) -> None:
    small = dataclasses.replace(
        CONFIG, population=12, generations=4, lots_per_generation=2, harder_when_parked=0.0
    )
    whole = evolve(small, "backwards", tmp_path / "whole")
    evolve(dataclasses.replace(small, generations=2), "backwards", tmp_path / "parts")
    parts = evolve(small, "backwards", tmp_path / "parts")
    for a, b in zip(whole, parts, strict=True):
        a.pop("seconds"), b.pop("seconds")
        assert a == pytest.approx(b)
    names = [tmp_path / run / "population" / "003.npy" for run in ("whole", "parts")]
    np.testing.assert_array_equal(np.load(names[0]), np.load(names[1]))


def test_the_spread_never_grows_beyond_its_limit() -> None:
    limited = dataclasses.replace(CONFIG, population=40, hidden=2, initial_std=0.2, max_std=0.2)
    sizes = []
    for config in (limited, dataclasses.replace(limited, max_std=0.0)):
        evolution = Evolution(config)
        for generation in range(60):  # the farther away from zero the better: the spread grows
            population = evolution.population(generation)
            evolution.learn(population, population.sum(axis=1), generation)
        sizes.append((population[1:] - population[0]).std())
    assert sizes[0] < 0.22 < 0.5 < sizes[1]


def test_lots_get_harder_only_after_success(tmp_path: Path) -> None:
    easy = dataclasses.replace(
        CONFIG, population=4, generations=3, lots_per_generation=2, harder_when_parked=0.0
    )
    stats = evolve(easy, "forwards", tmp_path / "easy")
    assert [s["near_difficulty"] for s in stats] == pytest.approx([0.0, 0.02, 0.04])


def test_every_move_has_its_network_and_the_last_one_does_the_rest() -> None:
    hidden = CONFIG.hidden
    three = np.random.default_rng(0).normal(0, 0.5, (5, weight_count(hidden, 3)))
    inputs = np.random.default_rng(1).normal(0, 1, (5, INPUTS))
    move = np.array([0, 1, 2, 3, 9])
    steering, _ = commands(three, inputs, hidden, move)
    one = one_network(hidden)
    for car, network in enumerate([0, 1, 2, 2, 2]):
        own = three[car : car + 1, network * one : (network + 1) * one]  # an old car has just one
        for any_move in (0, 1, 5):
            alone, _ = commands(own, inputs[car : car + 1], hidden, np.array([any_move]))
            assert alone[0] == steering[car]


def test_the_network_changes_when_the_car_stops_or_turns_back() -> None:
    """Three simple networks: forwards to a place, backwards to another one, and then forwards."""
    one, beside = one_network(1), 15
    weights = np.zeros((1, 3 * one))
    for network, (slope, place) in enumerate([(20.0, 0.2), (20.0, -0.2), (20.0, 0.0)]):
        weights[0, network * one + beside] = slope
        weights[0, network * one + INPUTS] = slope * place
        weights[0, network * one + INPUTS + 2] = 2.0
    lot = next(
        lot
        for seed in range(20)
        if (lot := generate_lot(seed, "backwards", PARKING)).kind == "right angle"
    )
    empty = dataclasses.replace(lot, parked=[])
    x = park_all(weights, [empty], 1)[0].x - lot.goal[0]
    far = int(np.argmax(x))
    back = far + int(np.argmin(x[far:]))
    assert x[far] > 0.1 and x[back] < -0.1 and x[-1] > x[back] + 0.1


def test_a_car_can_first_drive_forwards_and_then_only_backwards() -> None:
    weights = np.zeros((1, weight_count(1)))
    beside, one = 15, INPUTS
    weights[0, [beside, one]] = 20.0, 4.0  # the neuron of the first network is 0 at -0.2 m
    weights[0, one + 2] = 2.0  # from there to the speed
    weights[0, -1] = -1.0  # the second network always drives backwards
    lot = next(
        lot
        for seed in range(20)
        if (lot := generate_lot(seed, "backwards", PARKING)).kind == "right angle"
    )
    x = park_all(weights, [lot], 1)[0].x
    turn = int(np.argmax(x))
    assert x[turn] > lot.goal[0] + 0.15
    assert (np.diff(x[: turn - 2]) >= 0).all()
    assert (np.diff(x[turn + 1 :]) <= 0).all() and x[-1] < x[turn] - 0.3


@pytest.mark.parametrize("way", ["backwards", "sideways"])
def test_driving_past_the_space_brings_the_car_closer(way: str) -> None:
    """Without the place to change direction, the shortest way would go through the parked cars."""
    some = [generate_lot(seed, way, PARKING) for seed in range(12)]
    straight = np.zeros((12, weight_count(1)))
    straight[:, [one_network(1) - 1, -1]] = (
        1.0  # always forwards, which ends with "left" or the time limit
    )
    runs = park_all(straight, some, 1)
    for lot, drive in zip(some, runs, strict=True):
        assert drive.first_turn is not None and drive.last_turn is None
        assert lot.turn is not None and lot.turn[0] > lot.start[0] + 0.5
    still = park_all(np.zeros((12, weight_count(1))), some, 1)
    before = way_left_m(still, *_lasts(still))
    assert all(r.last_turn is not None for r in still)
    # A car that stopped at the place to change direction has only the rest of the way left
    there = [
        dataclasses.replace(r, last_turn=None, last_goal=_seen(lot.goal, lot.turn))
        for r, lot in zip(still, some, strict=True)
    ]
    after = way_left_m(there, *_lasts(there))
    assert (after < before - 0.5).all()


def _lasts(runs: list[ParkingRun]) -> tuple[np.ndarray, list, float]:
    return np.array([r.last_goal for r in runs]).T, [r.last_turn for r in runs], CONFIG.curve_m


def _seen(goal: tuple, place: tuple) -> tuple[float, float, float]:
    dx, dy = goal[0] - place[0], goal[1] - place[1]
    cos, sin = np.cos(place[2]), np.sin(place[2])
    turn = float(np.remainder(goal[2] - place[2] + np.pi, 2 * np.pi) - np.pi)
    return (dx * cos + dy * sin, -dx * sin + dy * cos, turn)


def test_the_whole_way_comes_after_getting_into_the_space() -> None:
    assert not any(whole_ways((0.0, CONFIG.near_until - 0.02), CONFIG))
    whole = whole_ways((0.0, CONFIG.near_until), CONFIG)
    assert sum(whole) == CONFIG.lots_per_generation / 2


def test_the_two_groups_of_lots_get_harder_on_their_own() -> None:
    def after(whole: int, near: int, now: tuple[float, float] = (0.2, 0.7)) -> tuple[float, float]:
        parked = [p for i in range(8) for p in (i < whole, i < near)]
        return harder(now, parked, whole_ways(now, CONFIG), CONFIG)

    assert after(0, 0) == after(5, 5) == (0.2, 0.7)
    assert after(6, 5) == pytest.approx((0.22, 0.7))
    assert after(0, 8) == pytest.approx((0.2, 0.72))
    assert after(8, 8, (1.0, 1.0)) == (1.0, 1.0)
    # At first there is only one group
    assert after(7, 5, (0.0, 0.2)) == pytest.approx((0.0, 0.22))
    assert after(6, 5, (0.0, 0.2)) == (0.0, 0.2)


def test_driving_away_costs_points() -> None:
    away = dataclasses.replace(run("stuck", 1.5), last_goal=(1.5, 0.0, 0.0))
    stayed = dataclasses.replace(away, last_goal=(1.0, 0.0, 0.0))
    assert score(away, CONFIG, LIMIT_S) < score(stayed, CONFIG, LIMIT_S) - 5


def test_a_car_without_errors_drives_as_before() -> None:
    seeds = list(range(8))
    some = [generate_lot(seed, "forwards", PARKING) for seed in seeds]
    plain = park_all(cars(8), some, CONFIG.hidden)
    perfect = park_all(cars(8), some, CONFIG.hidden, errors=random_errors(seeds, ERRORS, 0.0))
    for a, b in zip(plain, perfect, strict=True):
        assert a.end == b.end
        np.testing.assert_allclose(a.x, b.x, atol=1e-9)


def test_errors_change_the_drive_but_are_the_same_for_every_car_of_a_lot() -> None:
    lot = generate_lot(3, "forwards", PARKING)
    same = np.zeros((2, weight_count(CONFIG.hidden)))
    same[:, one_network(CONFIG.hidden) - 1] = 1.0  # always drives forwards
    a, b = park_all(same, [lot, lot], CONFIG.hidden, errors=random_errors([3, 3], ERRORS))
    plain = park_all(same[:1], [lot], CONFIG.hidden)[0]
    np.testing.assert_allclose(a.x, b.x)
    n = min(len(a.x), len(plain.x))
    assert np.abs(a.x[:n] - plain.x[:n]).max() > 0.005


def test_cars_with_the_guard_touch_nothing_whatever_they_do() -> None:
    """Random networks with the errors of a real car. Without the guard, many of them crash."""
    guard = load_config(ParkingGuardConfig, CONFIG_DIR / "parking_guard.yaml")
    seeds = list(range(120))
    some = [generate_lot(seed, "backwards", PARKING) for seed in seeds]
    weights = np.random.default_rng(3).normal(0, 0.6, (120, weight_count(CONFIG.hidden)))
    wrong = random_errors(seeds, ERRORS)
    free = park_all(weights, some, CONFIG.hidden, errors=wrong)
    guarded = park_all(weights, some, CONFIG.hidden, errors=wrong, guard=guard)
    assert sum(run.end == "hit" for run in free) > 10
    assert sum(run.end == "hit" for run in guarded) == 0


def test_an_evolution_can_start_from_another_one(tmp_path: Path) -> None:
    (tmp_path / "old" / "population").mkdir(parents=True)
    one = np.random.default_rng(0).normal(size=one_network(4)).astype(np.float32)
    np.save(tmp_path / "old" / "population" / "000.npy", one[None])
    tiny = dataclasses.replace(
        CONFIG, population=4, generations=1, lots_per_generation=2, hidden=4, near_until=0.0
    )
    evolve(tiny, "forwards", tmp_path / "new", 1, start_from=tmp_path / "old", start_difficulty=0.5)
    first = np.load(tmp_path / "new" / "population" / "000.npy")[0]
    np.testing.assert_allclose(first, np.tile(one, 2))


def test_an_evolution_can_start_from_one_car(tmp_path: Path) -> None:
    config = load_config(EvolveParkingConfig, CONFIG_DIR / "tune_parking.yaml")
    tiny = dataclasses.replace(
        config, population=6, lots_per_generation=1, generations=1, initial_std=1e-6
    )
    car = np.random.default_rng(0).normal(size=weight_count(config.hidden, 2))
    np.savez(tmp_path / "car.npz", weights=car)
    evolve(tiny, "forwards", tmp_path / "new", 1, start_from=tmp_path / "car.npz")
    first = np.load(tmp_path / "new" / "population" / "000.npy")
    np.testing.assert_allclose(first, np.tile(car, (6, 1)), atol=1e-4)


def test_hard_lots_come_again_until_most_cars_park_there() -> None:
    config = dataclasses.replace(CONFIG, hard_lots=2)
    hard = HardLots()
    assert hard.choose(0, config) == []
    hard.learn([5, 6, 7, 8], np.array([0.5, 0.95, 0.0, 0.8]))
    assert sorted(hard.seeds) == [5, 8]  # in 7 nobody parked, in 6 nearly all did
    assert sorted(hard.choose(1, config)) == [5, 8]
    hard.learn([5, 8], np.array([0.9, 0.6]))
    assert hard.seeds == [8]
    assert HardLots(np.array(hard.seeds)).choose(2, config) == [8]


def test_a_car_judges_by_itself_whether_it_has_parked() -> None:
    """It stands perfectly in its space, but one of the cars was told a wrong place."""
    lots = [generate_lot(3, "sideways", PARKING)] * 2
    errors = random_errors(
        [3, 3], load_config(ParkingErrorsConfig, CONFIG_DIR / "parking_errors.yaml")
    )
    errors = dataclasses.replace(errors, goal=np.array([[0.0, 0.0, 0.0], [0.0, 0.2, 0.0]]))
    car = load_config(CarConfig, CONFIG_DIR / "car.yaml")
    ring = load_config(DistanceRingConfig, CONFIG_DIR / "distance_ring.yaml")
    world = ParkingBatch(lots, car, ring, PARKING, errors)
    world.x, world.y, world.heading = (np.full(2, v) for v in lots[0].goal)
    assert world.in_space().tolist() == [True, True]
    assert world.in_space(believed=True).tolist() == [True, False]


def test_only_a_sideways_car_refuses_a_space_that_it_has_not_measured() -> None:
    def ends(way: str, refuse: bool) -> set[str]:
        lots = [generate_lot(seed, way, PARKING) for seed in range(8)]
        weights = np.zeros((8, one_network(CONFIG.hidden)))
        weights[:, -1] = -5.0  # the command for the speed, whatever it sees
        errors = random_errors(list(range(8)), ERRORS)
        runs = park_all(
            weights, lots, CONFIG.hidden, errors=errors, guard=GUARD, finder=FINDER, refuse=refuse
        )
        assert all(run.x[-1] <= run.x[0] + 0.01 for run in runs)  # they reverse at once
        return {run.end for run in runs}

    assert ends("sideways", refuse=True) == {"refused"}
    assert "refused" not in ends("sideways", refuse=False) | ends("backwards", refuse=True)
