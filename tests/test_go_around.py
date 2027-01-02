import math

import numpy as np
import pytest

from car.config import (
    CONFIG_DIR,
    CarConfig,
    DistanceRingConfig,
    GoAroundConfig,
    TrackConfig,
    load_config,
)
from car.go_around import AGE_STEPS, GoAround, ObstacleMap, seen_after
from car.interfaces import Command, Frame
from car.road import POINTS, SPACING_M, RoadMap
from car.road_driver import WheelOffset
from ml.evaluate import make_world
from ml.road_data import road_points
from sim.obstacles import Obstacle, RingSensor
from sim.physics import CarState
from sim.track import generate_track
from tools.around_test import NARROW_M, NO_ROOM_M, ROOM_M, make_driver, put_obstacles, run

CAR = load_config(CarConfig, CONFIG_DIR / "car.yaml")
RING = load_config(DistanceRingConfig, CONFIG_DIR / "distance_ring.yaml")
AROUND = load_config(GoAroundConfig, CONFIG_DIR / "go_around.yaml")
TRACK = load_config(TrackConfig, CONFIG_DIR / "track.yaml")
NORMAL = Command(0.1, 1.1)
STRAIGHT = np.stack([np.arange(POINTS) * SPACING_M, np.zeros(POINTS)], axis=1)


def seen(*obstacles: Obstacle) -> np.ndarray:
    return np.array(RingSensor(RING, obstacles, lambda: CarState(0.0, 0.0, 0.0)).read())


def decide(*obstacles: Obstacle) -> tuple[GoAround, Command]:
    around = GoAround(AROUND, RING, CAR, TRACK.road_width_m)
    for _ in range(3):
        command = around.command(STRAIGHT, seen(*obstacles), NORMAL)
    return around, command


def test_places_on_a_bent_road_and_back() -> None:
    angles = np.arange(POINTS) * SPACING_M / 0.8
    road = RoadMap(np.stack([0.8 * np.sin(angles), 0.8 - 0.8 * np.cos(angles) + 0.1], axis=1))
    for along, left in [(0.1, 0.15), (0.7, -0.2), (1.5, 0.05), (1.9, 0.0)]:
        where = road.locate(np.array([road.place(along, left)]))
        assert where[0][0] == pytest.approx(along, abs=0.06)
        assert where[1][0] == pytest.approx(left, abs=0.01)


def test_the_road_points_lie_on_the_middle() -> None:
    track = generate_track(3, TRACK)
    x, y, heading = track.pose_at(2.0)
    points = road_points(track, x, y, heading, 1)
    assert np.allclose(points[0], 0.0, atol=1e-6)
    assert points[1, 0] == pytest.approx(SPACING_M, abs=0.01)
    # Driving the other way, the road in front is the one that was behind
    other = road_points(track, x, y, heading + math.pi, -1)
    assert other[1, 0] == pytest.approx(SPACING_M, abs=0.01)


def test_the_map_finds_an_obstacle_and_forgets_it() -> None:
    obstacles = ObstacleMap(RING)
    thing = Obstacle(0.7, 0.1, radius_m=0.05)
    for _ in range(3):
        places = obstacles.look(seen(thing))
    far = np.hypot(places[:, 0] - 0.7, places[:, 1] - 0.1)
    assert len(places) and far.min() < 0.06 and far.max() < 0.13
    for _ in range(AGE_STEPS + 1):  # most are gone at once, those between two zones a bit later
        places = obstacles.look(seen())
    assert len(places) == 0


def test_on_a_free_road_the_network_drives() -> None:
    around, command = decide()
    assert command == NORMAL and not around.active
    around, command = decide(Obstacle(0.8, 0.40, radius_m=0.08))  # beside the road
    assert command == NORMAL and not around.active


@pytest.mark.parametrize("left", [0.12, -0.12])
def test_it_passes_on_the_side_with_more_room(left: float) -> None:
    around, command = decide(Obstacle(0.9, left, radius_m=0.05))
    assert around.active and not around.blocked
    assert command.steering * left < 0 and around.left_m * left < 0
    assert 0 < command.speed <= AROUND.slow_mps
    # The body fits between the obstacle and the edge of the road
    assert abs(around.left_m) + RING.half_width_m <= TRACK.road_width_m / 2
    assert abs(around.left_m - left) > 0.05 + RING.half_width_m


def test_it_knows_that_its_nose_is_outside_in_a_bend() -> None:
    def place(bend_per_m: float) -> float:
        around = GoAround(AROUND, RING, CAR, TRACK.road_width_m)
        return around._best_place(np.array([0.05]), 1.0, bend_per_m)[0]

    # The obstacle is on the left. In a bend to the right, the nose is nearer to it than the
    # rear axle, so the car drives farther to the right.
    assert place(-1 / 0.7) < place(0.0) < 0


def test_without_room_it_waits_and_drives_on_when_the_way_is_free() -> None:
    around, command = decide(Obstacle(0.5, 0.0, radius_m=0.15))
    assert around.blocked and command.speed == 0.0
    for _ in range(AGE_STEPS + 1):
        command = around.command(STRAIGHT, seen(), NORMAL)
    assert not around.blocked and command.speed > 0


def test_a_car_that_is_stuck_drives_back_and_then_forwards_again() -> None:
    around = GoAround(AROUND, RING, CAR, TRACK.road_width_m)
    readings, driven, speeds = seen(Obstacle(0.5, 0.12, radius_m=0.05)), 0.0, []
    for _ in range(500):
        speed = around.command(STRAIGHT, readings, NORMAL).speed
        speeds.append(speed)
        step = min(speed, 0.0) / CAR.control_rate_hz  # the guard never lets it drive forwards
        driven += step
        around.moved(step, 0.0, 0.0)
        around._map = ObstacleMap(RING)  # the readings do not change in this test
    backwards = [s < 0 for s in speeds]
    assert speeds[0] > 0 and any(backwards) and around._tries == AROUND.tries
    assert speeds[-1] > 0  # then it only waits for a free way
    assert driven >= -(AROUND.tries - 1) * (AROUND.back_up_m + 0.02)


def test_places_are_moved_by_the_cars_own_movement() -> None:
    places = np.array([[1.0, 0.0], [0.5, 0.3]])
    assert np.allclose(seen_after(places, 0.5, 0.0, 0.0), [[0.5, 0.0], [0.0, 0.3]])
    # After a quarter turn to the left, what was in front is on the right
    assert np.allclose(seen_after(places, 0.0, 0.0, math.pi / 2), [[0.0, -1.0], [0.3, -0.5]])


@pytest.mark.parametrize("left", [0.12, -0.12])
def test_beside_the_middle_it_steers_back(left: float) -> None:
    """The road is free again, and the car stands `left` of its middle."""
    around = GoAround(AROUND, RING, CAR, TRACK.road_width_m)
    road = STRAIGHT - [0.0, left]
    command = around.command(road, seen(), NORMAL)
    assert around.active and command.steering * left < 0


def test_the_network_drives_only_when_the_safety_layer_allows_it() -> None:
    around = GoAround(AROUND, RING, CAR, TRACK.road_width_m)
    command = around.command(STRAIGHT, seen(), NORMAL, allowed=False)
    assert around.active and 0 < command.speed <= AROUND.slow_mps
    assert around.command(STRAIGHT, seen(), NORMAL) == NORMAL and not around.active


def test_it_does_not_leave_the_road_backwards() -> None:
    thing = seen(Obstacle(0.5, 0.0, radius_m=0.05))
    far = TRACK.road_width_m / 2 - RING.half_width_m + AROUND.back_out_m
    for left, backs_up in [(0.10, True), (far + 0.01, False)]:
        around = GoAround(AROUND, RING, CAR, TRACK.road_width_m)
        around.command(STRAIGHT - [0.0, left], thing, NORMAL)
        around._to_back_up_m = 0.3
        command = around.command(STRAIGHT - [0.0, left], thing, NORMAL)
        assert (command.speed < 0) == backs_up


def test_it_does_not_back_up_beside_the_way_it_came() -> None:
    thing = seen(Obstacle(0.5, 0.0, radius_m=0.05))
    for aside, backs_up in [(0.0, True), (0.05, False)]:
        around = GoAround(AROUND, RING, CAR, TRACK.road_width_m)
        road = STRAIGHT - [0.0, 0.05]  # the car is left of the middle
        around.command(road, thing, NORMAL)
        for _ in range(20):
            around.moved(0.02, 0.0, 0.0)
        around._points = None
        around.command(road, thing, NORMAL)
        around._to_back_up_m = 0.3
        around.moved(-0.02, aside, 0.0)  # the image still shows the car at the same place
        around._points = None
        assert (around.command(road, thing, NORMAL).speed < 0) == backs_up


def test_a_near_look_counts_more_than_a_far_one() -> None:
    """A place that was too narrow from nearby stays expensive, when the car looks from far away."""

    def costs(first_look_m: float, second_look_m: float) -> float:
        around = GoAround(AROUND, RING, CAR, TRACK.road_width_m)
        around.left_m = 0.0
        around._best_place(np.array([0.20]), first_look_m, 0.0)
        around._best_place(np.array([-0.20]), second_look_m, 0.0)
        return float(around._cost[-1] - around._cost[0])  # left compared to right

    assert costs(0.3, 1.0) > 0 > costs(1.0, 0.3)


@pytest.mark.parametrize("offset_deg", [2.0, -1.5])
def test_it_learns_that_the_wheels_are_crooked(offset_deg: float) -> None:
    offset, real = WheelOffset(CAR), math.radians(offset_deg)
    for _ in range(200):
        offset.told(0.2)
        wheel = offset._wheel_rad + real
        offset.moved(0.02, 0.02 * math.tan(wheel) / CAR.wheelbase_m)
    assert offset.rad == pytest.approx(real, abs=math.radians(0.1))


def test_narrow_gaps_are_narrow() -> None:
    for seed in range(20):
        track = generate_track(seed, TRACK)
        for o in put_obstacles(track, seed, 1, "narrow")[:3]:
            left = track.locate(o.x_m, o.y_m).center_error_m
            room = track.road_width_m / 2 + abs(left) - o.radius_m
            assert NARROW_M - 0.005 <= room <= ROOM_M + 0.005


@pytest.mark.parametrize("mode", ["room", "no room"])
def test_the_obstacles_of_the_test_leave_the_room_they_should(mode: str) -> None:
    for seed in range(30):
        track = generate_track(seed, TRACK)
        for o in put_obstacles(track, seed, 1, mode)[: 3 if mode == "room" else 1]:
            left = track.locate(o.x_m, o.y_m).center_error_m
            room = track.road_width_m / 2 + abs(left) - o.radius_m
            assert room >= ROOM_M - 0.005 if mode == "room" else room <= NO_ROOM_M + 0.005


def test_it_drives_around_and_stops_in_the_simulator() -> None:
    """With the true road. The whole car is tested with tools/around_test.py."""
    lap = run(3, "room", None)
    assert lap.end == "finished" and lap.passed == 3 and lap.smallest_gap_m > 0.01
    stop = run(3, "no room", None)
    assert stop.end == "stopped" and stop.passed == 0 and stop.smallest_gap_m > 0.01


class Ring:
    def __init__(self, values: list[float | None]) -> None:
        self.values = values

    def read(self) -> list[float | None]:
        return self.values


@pytest.mark.parametrize("broken", ["sensor", "old image", "road finder"])
def test_the_driver_stops_when_something_is_broken(broken: str) -> None:
    world = make_world(2, 1, False, network_rows_only=True)
    world.reset()
    driver = make_driver(world, 1, None, CONFIG_DIR.parent / "models" / "driver.onnx")
    free = [RING.max_range_m] * (RING.sensors * RING.zones)
    ring, clock = Ring(free), 0.0

    def step() -> Command | None:
        return driver.step(
            world, ring, world, lambda: (0.0, 0.0, 0.0), lambda: world.time_s + clock
        )

    assert step() is not None
    if broken == "sensor":
        ring.values = [None, *free[1:]]
    elif broken == "old image":
        clock = 1.0
    else:

        def fails(_: Frame) -> np.ndarray:
            raise RuntimeError("no road")

        driver._road_finder = fails
    for _ in range(3):
        command = step()
    assert command is None and driver.safety.stopped
