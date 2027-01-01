import math

import numpy as np
import pytest

from car.config import (
    CONFIG_DIR,
    CameraConfig,
    CarConfig,
    DistanceSensorConfig,
    SafetyConfig,
    TrackConfig,
    load_config,
)
from car.drive import safe_control_step
from car.safety import SafetyLayer
from ml.evaluate import expert_policy
from sim.expert import Expert
from sim.obstacles import CAR_FRONT_M, CAR_HALF_WIDTH_M, Obstacle, RaySensor, gap_m
from sim.physics import CarState
from sim.track import generate_track
from sim.world import World
from tools.obstacle_test import bend_rad, straightest_place

CAMERA = load_config(CameraConfig, CONFIG_DIR / "camera.yaml")
CAR = load_config(CarConfig, CONFIG_DIR / "car.yaml")
TRACK = load_config(TrackConfig, CONFIG_DIR / "track.yaml")
SENSOR = load_config(DistanceSensorConfig, CONFIG_DIR / "distance_sensor.yaml")
POSES = [CarState(0.0, 0.0, 0.0), CarState(1.2, -0.7, 2.0), CarState(-0.5, 0.9, -1.1)]


def placed(state: CarState, forward: float, left: float, radius: float = 0.08) -> Obstacle:
    cos, sin = math.cos(state.heading_rad), math.sin(state.heading_rad)
    x = state.x_m + forward * cos - left * sin
    return Obstacle(x, state.y_m + forward * sin + left * cos, radius)


def read(state: CarState, *obstacles: Obstacle) -> float:
    return RaySensor(SENSOR, obstacles, lambda: state).read()


@pytest.mark.parametrize("state", POSES)
def test_sensor_measures_the_distance_to_the_nearest_obstacle(state: CarState) -> None:
    near = placed(state, SENSOR.forward_offset_m + 0.5 + 0.08, 0.0)
    far = placed(state, SENSOR.forward_offset_m + 1.2, 0.0)
    assert read(state, far, near) == pytest.approx(0.5)


@pytest.mark.parametrize("state", POSES)
def test_sensor_sees_only_its_cone(state: CarState) -> None:
    clear = SENSOR.max_range_m
    assert read(state) == clear
    assert read(state, placed(state, 3.0, 0.0)) == clear  # out of range
    assert read(state, placed(state, -0.6, 0.0)) == clear  # behind
    edge = math.tan(SENSOR.beam_rad / 2)  # at 1 m from the sensor
    forward = SENSOR.forward_offset_m + 1.0
    for side in (1, -1):
        assert read(state, placed(state, forward, side * (edge + 0.05))) < 1.1
        assert read(state, placed(state, forward, side * (edge + 0.12))) == clear


@pytest.mark.parametrize("state", POSES)
def test_gap_between_car_and_obstacle(state: CarState) -> None:
    ahead = placed(state, CAR_FRONT_M + 0.3 + 0.08, 0.0)
    beside = placed(state, 0.1, CAR_HALF_WIDTH_M + 0.2 + 0.08)
    assert gap_m(ahead, state) == pytest.approx(0.3)
    assert gap_m(beside, state) == pytest.approx(0.2)
    assert gap_m(placed(state, 0.1, 0.0), state) < 0  # contact


@pytest.mark.parametrize("left", [0.0, 0.2, -0.2])
def test_camera_sees_the_obstacle_standing_on_the_floor(left: float) -> None:
    """The bottom edge must be where the nearest floor point of the cylinder is."""
    world = World(generate_track(0, TRACK), CAR, CAMERA, TRACK)
    state = world.state
    before = world.read().image
    obstacle = placed(state, 1.0, left)
    world.obstacles.append(obstacle)
    changed = np.any(world.read().image != before, axis=2)
    rows, columns = np.nonzero(changed)

    focal = CAMERA.image_width_px / 2 / math.tan(CAMERA.horizontal_fov_rad / 2)
    ahead = 1.0 - CAMERA.forward_offset_m
    angle = math.atan2(CAMERA.height_m, ahead - obstacle.radius_m) - CAMERA.pitch_down_rad
    bottom = (CAMERA.image_height_px - 1) / 2 + focal * math.tan(angle)
    assert rows.max() == pytest.approx(bottom, abs=2)
    middle = (CAMERA.image_width_px - 1) / 2
    assert np.sign(round((middle - columns.mean()) / 10)) == np.sign(left)
    assert rows.min() < 71  # taller than the camera, so it reaches above the horizon


def test_car_stops_before_an_obstacle_and_stays_there() -> None:
    track = generate_track(3, TRACK)
    world = World(track, CAR, CAMERA, TRACK, network_rows_only=True)
    place = straightest_place(track, 1)
    assert bend_rad(track, place, 1) < math.radians(15)
    obstacle = Obstacle(*track.pose_at(place)[:2])
    world.obstacles.append(obstacle)
    world.reset(progress_m=place - 2.5)
    sensor = RaySensor(SENSOR, world.obstacles, lambda: world.state)
    safety = SafetyLayer(load_config(SafetyConfig, CONFIG_DIR / "safety.yaml"), 0.05)
    policy = expert_policy(world, Expert(track, CAR))
    top_speed = 0.0
    for _ in range(160):
        safe_control_step(world, sensor, world, policy, safety, lambda: world.time_s)
        world.advance(0.05)
        top_speed = max(top_speed, world.state.speed_mps)
    assert top_speed > 1.0
    assert "obstacle" in safety.stop_reason
    assert world.state.speed_mps < 1e-3
    assert gap_m(obstacle, world.state) > 0.1
