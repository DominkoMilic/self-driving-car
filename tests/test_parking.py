import math

import numpy as np
import pytest

from car.config import (
    CONFIG_DIR,
    CarConfig,
    DistanceRingConfig,
    ParkingConfig,
    ParkingErrorsConfig,
    load_config,
)
from car.interfaces import Command
from car.surround import free_space_m, ring_zones, slice_rad
from ml.shortest_way import shortest_way_m
from sim.parking import (
    CAR_HALF_LENGTH_M,
    CAR_HALF_WIDTH_M,
    SEEN_M,
    WAYS,
    Errors,
    Lot,
    ParkingBatch,
    _on_the_way_in,
    corners_of,
    generate_lot,
    random_errors,
)
from sim.physics import CarState, step

CAR = load_config(CarConfig, CONFIG_DIR / "car.yaml")
RING = load_config(DistanceRingConfig, CONFIG_DIR / "distance_ring.yaml")
CONFIG = load_config(ParkingConfig, CONFIG_DIR / "parking.yaml")


def batch(lots: list[Lot]) -> ParkingBatch:
    return ParkingBatch(lots, CAR, RING, CONFIG)


def lots(way: str, count: int = 30, difficulty: float = 1.0) -> list[Lot]:
    return [generate_lot(seed, way, CONFIG, difficulty) for seed in range(count)]


def outline(box: np.ndarray, points: int = 400) -> np.ndarray:
    """Points all around a parked car."""
    corners = corners_of(box)
    parts = np.linspace(0, 1, points)[:, None]
    return np.concatenate(
        [a + parts * (b - a) for a, b in zip(corners, np.roll(corners, -1, 0), strict=True)]
    )


@pytest.mark.parametrize("way", WAYS)
def test_easy_lots_start_near_the_space_on_a_way_that_the_car_can_drive(way: str) -> None:
    for lot in lots(way, 40, 0.0):
        assert math.dist(lot.start[:2], lot.goal[:2]) < 0.26
        # From share 1 to 0 in small steps: straight or in one curve, and never sideways
        way_in = [_on_the_way_in(lot.goal, way, 0.8, share)[0] for share in np.linspace(1, 0, 200)]
        assert way_in[0] == pytest.approx((-0.8, 0.0, 0.0), abs=1e-9)
        step = max(math.dist(a[:2], b[:2]) for a, b in zip(way_in, way_in[1:], strict=False))
        for a, b in zip(way_in, way_in[1:], strict=False):
            middle = (a[2] + b[2]) / 2
            dx, dy = b[0] - a[0], b[1] - a[1]
            assert abs(dx * math.sin(middle) - dy * math.cos(middle)) < 1e-4
            assert abs(b[2] - a[2]) <= step / 0.365


@pytest.mark.parametrize("way", WAYS)
def test_same_seed_gives_the_same_lot_and_others_differ(way: str) -> None:
    assert generate_lot(3, way, CONFIG) == generate_lot(3, way, CONFIG)
    assert generate_lot(3, way, CONFIG) != generate_lot(4, way, CONFIG)


@pytest.mark.parametrize("difficulty", [0.0, 0.3, 0.7, 1.0])
@pytest.mark.parametrize("way", WAYS)
def test_every_lot_is_fair(way: str, difficulty: float) -> None:
    """Nothing stands in the wanted space, at the start or in another parked car."""
    some = lots(way, 200, difficulty)
    at_start = batch(some)
    nothing = np.zeros(len(some))
    at_start.advance(nothing, nothing, nothing == 0)
    assert not at_start.hit.any()
    at_goal = batch(some)
    at_goal.x, at_goal.y, at_goal.heading = np.array([lot.goal for lot in some]).T.copy()
    at_goal.speed, at_goal.steer = np.zeros((2, len(some)))  # easy lots start moving
    assert at_goal.in_space().all()
    for _ in range(10):
        at_goal.advance(nothing, nothing, nothing == 0)
    assert at_goal.parked.all()
    for lot in some:
        for i, a in enumerate(lot.parked):
            for b in lot.parked[i + 1 :]:
                apart = math.hypot(a.x_m - b.x_m, a.y_m - b.y_m)
                assert apart > 2 * CAR_HALF_WIDTH_M


def test_all_kinds_and_sides_occur() -> None:
    some = lots("forwards", 60)
    assert {lot.kind for lot in some} == {"right angle", "slanted"}
    assert {lot.side for lot in some} == {1, -1}
    assert {lot.kind for lot in lots("sideways")} == {"beside"}


def test_the_car_never_has_to_turn_more_than_a_right_angle() -> None:
    for way in WAYS:
        for lot in lots(way, 60):
            turn = math.remainder(lot.goal[2], 2 * math.pi)
            assert abs(turn) <= math.pi / 2 + 1e-9


def test_the_batch_moves_like_the_physics_of_the_track() -> None:
    some = lots("backwards", 20)
    cars = batch(some)
    cars._parked[:] = 1e3  # nothing to hit
    states = [CarState(*lot.start) for lot in some]
    rng = np.random.default_rng(0)
    for _ in range(40):
        steering, speed = rng.uniform(-1.2, 1.2, 20), rng.uniform(-0.8, 1.4, 20)
        cars.advance(steering, speed, np.ones(20, dtype=bool))
        for i in range(20):
            for _ in range(5):
                states[i] = step(states[i], Command(steering[i], speed[i]), CAR)
    np.testing.assert_allclose(cars.x, [s.x_m for s in states], atol=1e-9)
    np.testing.assert_allclose(cars.y, [s.y_m for s in states], atol=1e-9)
    np.testing.assert_allclose(cars.heading, [s.heading_rad for s in states], atol=1e-9)
    np.testing.assert_allclose(cars.speed, [s.speed_mps for s in states], atol=1e-9)


def scattered(way: str, count: int = 24) -> tuple[list[Lot], ParkingBatch]:
    """Cars at random places in and around the lane."""
    some = lots(way, count)
    cars = batch(some)
    rng = np.random.default_rng(1)
    cars.x = rng.uniform(-1, 1, count)
    cars.y = rng.uniform(-0.7, 0.7, count)
    cars.heading = rng.uniform(-4, 4, count)
    return some, cars


@pytest.mark.parametrize("way", WAYS)
def test_contact_is_found_exactly(way: str) -> None:
    some, cars = scattered(way, 200)
    still = np.zeros(200)
    cars.advance(still, still, still == 0)
    for i in range(len(some)):
        cos, sin = math.cos(cars.heading[i]), math.sin(cars.heading[i])
        own = np.array([cars.x[i] + 0.085 * cos, cars.y[i] + 0.085 * sin, cars.heading[i]])
        touching = False
        for box in some[i].parked:
            other = np.array([box.x_m, box.y_m, box.heading_rad])
            touching |= contains(own, outline(other)) or contains(other, outline(own))
        assert touching == cars.hit[i]
    assert 20 < cars.hit.sum() < 180


def contains(box: np.ndarray, points: np.ndarray) -> bool:
    dx, dy = points[:, 0] - box[0], points[:, 1] - box[1]
    along = np.abs(dx * math.cos(box[2]) + dy * math.sin(box[2]))
    across = np.abs(-dx * math.sin(box[2]) + dy * math.cos(box[2]))
    return bool(np.any((along <= CAR_HALF_LENGTH_M) & (across <= CAR_HALF_WIDTH_M)))


@pytest.mark.parametrize("way", WAYS)
def test_sensors_measure_the_parked_cars(way: str) -> None:
    """Compared with many points around every parked car, one zone and one car at a time."""
    some, cars = scattered(way)
    still = np.zeros(len(some))
    cars.advance(still, still, still == 0)  # finds the cars that stand in another one
    assert (~cars.hit).sum() > 8
    readings, spaces = cars.readings(), cars.free_space_m()
    half = slice_rad(RING) / 2
    for i, lot in enumerate(some):
        if cars.hit[i]:
            continue
        points = np.concatenate(
            [outline(np.array([b.x_m, b.y_m, b.heading_rad]), 4000) for b in lot.parked]
        )
        dx, dy = points[:, 0] - cars.x[i], points[:, 1] - cars.y[i]
        cos, sin = math.cos(cars.heading[i]), math.sin(cars.heading[i])
        forward, left = dx * cos + dy * sin, -dx * sin + dy * cos
        for k, zone in enumerate(ring_zones(RING)):
            x, y = forward - zone.forward_m, left - zone.left_m
            turn = np.remainder(np.arctan2(y, x) - zone.angle_rad + np.pi, 2 * np.pi) - np.pi
            distance = np.hypot(x, y)
            wide = distance[np.abs(turn) <= half + 0.01].min(initial=SEEN_M)
            narrow = distance[np.abs(turn) <= half - 0.01].min(initial=SEEN_M)
            assert wide - 0.002 <= readings[i, k] <= narrow + 0.002
        full = [float(r) if r < SEEN_M else RING.max_range_m for r in readings[i]]
        expected = np.minimum(np.array(free_space_m(full, RING), dtype=float), SEEN_M)
        np.testing.assert_allclose(spaces[i], expected, atol=1e-5)


def test_a_car_that_hit_something_stays_there() -> None:
    lot = generate_lot(0, "forwards", CONFIG)
    cars = batch([lot])
    full = np.ones(1)
    for _ in range(200):
        cars.advance(full * lot.side, full, full == 1)
    assert cars.hit[0]
    place = cars.x[0], cars.y[0]
    cars.advance(-full, -full, full == 1)
    assert (cars.x[0], cars.y[0]) == place
    assert not cars.parked[0]


def test_parked_needs_the_right_direction_and_standing_still() -> None:
    lot = generate_lot(0, "forwards", CONFIG)
    cars = batch([lot])
    x, y, heading = lot.goal
    for turn, good in ((0.0, True), (math.radians(8), True), (math.radians(12), False)):
        cars.x[:], cars.y[:], cars.heading[:] = x, y, heading + turn
        roomy = cars._space.copy()
        cars._space[:, 2:] = 1.0  # only the direction counts here
        assert cars.in_space()[0] == good
        cars._space = roomy
    backwards = batch([lot])
    middle = 2 * 0.085
    backwards.x[:] = x + middle * math.cos(heading)
    backwards.y[:] = y + middle * math.sin(heading)
    backwards.heading[:] = heading + math.pi
    assert not backwards.in_space()[0]


def test_random_errors_stay_in_their_ranges_and_scale() -> None:
    ranges = load_config(ParkingErrorsConfig, CONFIG_DIR / "parking_errors.yaml")
    seeds = list(range(300))
    full, half = random_errors(seeds, ranges), random_errors(seeds, ranges, 0.5)
    assert np.abs(full.goal[:, :2]).max() <= ranges.place_error_m
    assert np.abs(full.goal[:, 2]).max() <= ranges.place_error_turn_rad
    for name in ("delay_s", "steer_lag_scale", "steer_offset_rad", "speed_scale"):
        values, (low, high) = getattr(full, name), getattr(ranges, name)
        assert low <= values.min() < low + 0.1 * (high - low)
        assert high - 0.1 * (high - low) < values.max() <= high
    np.testing.assert_allclose(half.goal, full.goal / 2)
    np.testing.assert_allclose(half.speed_scale - 1, (full.speed_scale - 1) / 2)


def test_errors_change_the_car_but_not_where_the_space_really_is() -> None:
    lot = generate_lot(3, "forwards", CONFIG)
    n = 3
    errors = Errors(
        goal=np.array([[0.0, 0, 0], [0.02, 0, 0], [0, 0, 0]]),
        sensor_noise_m=np.zeros(n),
        delay_s=np.zeros(n),
        steer_lag_scale=np.ones(n),
        steer_offset_rad=np.array([0.0, 0.0, 0.03]),
        speed_scale=np.array([1.0, 0.5, 1.0]),
    )
    world = ParkingBatch([lot] * n, CAR, RING, CONFIG, errors)
    real, believed = world.goal_in_car_frame(), world.goal_in_car_frame(believed=True)
    gap = np.hypot(real[0] - believed[0], real[1] - believed[1])
    np.testing.assert_allclose(gap, [0, 0.02, 0], atol=1e-12)
    begin = world.x.copy()
    for _ in range(40):
        world.advance(np.zeros(n), np.full(n, 0.2), np.ones(n, dtype=bool))
    driven = world.x - begin
    assert driven[1] == pytest.approx(driven[0] / 2, rel=0.02)
    assert world.heading[2] > world.heading[0] + 0.05


def test_easy_lots_start_on_the_move_and_full_ones_standing() -> None:
    for way in WAYS:
        for seed in range(40):
            full = generate_lot(seed, way, CONFIG)
            assert full.start_speed_mps == pytest.approx(0, abs=1e-9)
            easy = generate_lot(seed, way, CONFIG, 0.0)
            assert easy.start_speed_mps == pytest.approx(0.3 if way == "forwards" else -0.3)
    # A car that keeps its speed and steering stays on its way, here in the curve into the space
    lot = next(
        lot
        for seed in range(200)
        if abs((lot := generate_lot(seed, "backwards", CONFIG, 0.4)).start_curvature) > 1
    )
    world = batch([lot])
    steering, speed = world.steer / CAR.max_steer_rad, world.speed.copy()
    before = shortest_way_m(*world.goal_in_car_frame(), 0.37)[0]
    for _ in range(10):
        world.advance(steering, speed, np.ones(1, dtype=bool))
    driven = 0.3 * 10 / CAR.control_rate_hz
    after = shortest_way_m(*world.goal_in_car_frame(), 0.37)[0]
    assert before - after == pytest.approx(driven, rel=0.15)


def test_an_easy_lot_can_start_at_the_beginning_of_the_way() -> None:
    for way in WAYS:
        for seed in range(20):
            lot = generate_lot(seed, way, CONFIG, 0.0, whole_way=True)
            assert lot.start == pytest.approx((-CONFIG.start_before_m[0], 0.0, 0.0), abs=1e-9)
            assert lot.start_speed_mps == pytest.approx(0, abs=1e-9)
            near = generate_lot(seed, way, CONFIG, 0.0)
            assert (lot.goal, lot.parked) == (near.goal, near.parked)
            assert generate_lot(seed, way, CONFIG, 1.0, whole_way=True) == generate_lot(
                seed, way, CONFIG
            )


def test_easy_lots_never_start_far_out() -> None:
    """Parking backwards first needs driving forwards only when the car starts early on its way."""

    def starts(difficulty: float) -> np.ndarray:
        lots = [generate_lot(seed, "backwards", CONFIG, difficulty) for seed in range(200)]
        return np.array([lot.start[0] for lot in lots])

    assert starts(0.3).min() > 0
    assert starts(0.6).min() > starts(1.0).max()
