import dataclasses
import math

import numpy as np
import pytest

from car.config import CONFIG_DIR, CameraConfig, CarConfig, TrackConfig, load_config
from car.interfaces import Actuator, Camera, Command
from sim.track import generate_track
from sim.world import World

CAR = load_config(CarConfig, CONFIG_DIR / "car.yaml")
CAMERA = load_config(CameraConfig, CONFIG_DIR / "camera.yaml")
TRACK = load_config(TrackConfig, CONFIG_DIR / "track.yaml")


def make_world(delay_s: float = 0.0) -> World:
    car = dataclasses.replace(CAR, command_delay_s=delay_s)
    return World(generate_track(0, TRACK), car, CAMERA, TRACK)


def test_world_is_a_camera_and_an_actuator() -> None:
    world = make_world()
    camera: Camera = world
    actuator: Actuator = world
    actuator.apply(Command(0.0, 1.0))
    world.advance(0.5)
    frame = camera.read()
    assert frame.t == pytest.approx(0.5)
    assert frame.image.shape == (240, 320, 3)
    assert world.state.speed_mps > 0.5


def test_command_takes_effect_after_the_delay() -> None:
    world = make_world(delay_s=0.15)
    world.apply(Command(0.0, 1.0))
    world.advance(0.15)
    assert world.state.speed_mps == 0.0
    world.advance(0.01)
    assert world.state.speed_mps > 0.0


def test_stop_brakes_and_holds_the_steering() -> None:
    world = make_world()
    world.apply(Command(0.5, 1.0))
    world.advance(1.0)
    world.stop()
    world.advance(3.0)
    assert world.state.speed_mps == pytest.approx(0.0, abs=0.001)
    assert world.state.steer_rad == pytest.approx(0.5 * CAR.max_steer_rad)


def test_reset_places_the_car_and_clears_the_run() -> None:
    world = make_world(delay_s=0.15)
    world.apply(Command(1.0, 1.0))
    world.advance(1.0)
    world.apply(Command(1.0, 1.0))  # still waiting when the world is reset
    world.reset(progress_m=3.0, left_m=0.1, turn_left_rad=math.radians(-15))
    assert world.position.center_error_m == pytest.approx(0.1, abs=1e-3)
    assert world.heading_error_rad == pytest.approx(math.radians(-15), abs=0.02)
    assert world.time_s == 0.0 and world.laps.laps == 0
    world.advance(1.0)
    assert world.state.speed_mps == 0.0


def test_off_track_is_reported() -> None:
    world = make_world()
    world.reset(left_m=0.2)
    assert not world.off_track
    world.reset(left_m=-0.3)
    assert world.off_track


def test_same_commands_give_the_same_images() -> None:
    def run() -> np.ndarray:
        world = make_world(delay_s=0.05)
        for i in range(20):
            world.apply(Command(math.sin(i), 1.0))
            world.advance(0.05)
        return world.read().image

    assert np.array_equal(run(), run())


def test_reset_can_face_the_car_the_other_way_round() -> None:
    world = make_world()
    world.reset()
    forwards = world.state.heading_rad
    world.reset(direction=-1)
    turn = (world.state.heading_rad - forwards + math.pi) % (2 * math.pi) - math.pi
    assert abs(turn) == pytest.approx(math.pi)
    assert world.direction == -1
    assert abs(world.position.center_error_m) == pytest.approx(0.0, abs=1e-6)


def test_off_centre_start_is_measured_from_the_way_the_car_faces() -> None:
    """`left_m` means the car's left, so the two directions start on opposite sides."""
    world = make_world()
    world.reset(left_m=0.12, direction=1)
    forwards = world.position.center_error_m
    world.reset(left_m=0.12, direction=-1)
    backwards = world.position.center_error_m
    assert forwards == pytest.approx(0.12, abs=1e-3)
    assert backwards == pytest.approx(-0.12, abs=1e-3)


@pytest.mark.parametrize("direction", [1, -1])
@pytest.mark.parametrize("side", [1, -1])
def test_errors_are_relative_to_the_driving_direction(direction: int, side: int) -> None:
    world = make_world()
    turn = math.radians(10)
    world.reset(3.0, left_m=side * 0.1, turn_left_rad=side * turn, direction=direction)
    assert world.center_error_m == pytest.approx(side * 0.1, abs=1e-3)
    assert world.heading_error_rad == pytest.approx(side * turn, abs=0.03)
