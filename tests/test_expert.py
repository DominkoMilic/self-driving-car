import dataclasses
import math

import pytest

from car.config import CONFIG_DIR, CameraConfig, CarConfig, TrackConfig, load_config
from sim.expert import MAX_LOOKAHEAD_M, MIN_LOOKAHEAD_M, Expert, ReverseDriver, lookahead_m
from sim.physics import CarState
from sim.track import generate_track
from sim.world import World

CAR = load_config(CarConfig, CONFIG_DIR / "car.yaml")
CAMERA = load_config(CameraConfig, CONFIG_DIR / "camera.yaml")
TRACK = load_config(TrackConfig, CONFIG_DIR / "track.yaml")

ACCEPTANCE_SEEDS = range(50)
TARGET_LAPS = 2
MAX_CENTER_ERROR_M = 0.10
TIMEOUT_S = 150.0


def drive(seed: int, direction: int, delay_s: float = 0.0) -> tuple[int, float, bool]:
    """Drive with the expert. Return laps completed, worst centre error and whether it left."""
    car = dataclasses.replace(CAR, command_delay_s=delay_s)
    track = generate_track(seed, TRACK)
    world = World(track, car, CAMERA, TRACK)
    world.reset(direction=direction)
    expert = Expert(track, car, direction)
    period = 1 / car.control_rate_hz
    worst = 0.0
    while world.laps.laps < TARGET_LAPS and world.time_s < TIMEOUT_S:
        world.apply(expert.command(world.state, world.position))
        world.advance(period)
        worst = max(worst, abs(world.position.center_error_m))
        if world.off_track:
            return world.laps.laps, worst, True
    return world.laps.laps, worst, False


def test_lookahead_grows_with_speed_between_its_limits() -> None:
    assert lookahead_m(0.0) == MIN_LOOKAHEAD_M
    assert lookahead_m(10.0) == MAX_LOOKAHEAD_M
    assert lookahead_m(1.0) == pytest.approx(0.6)
    assert lookahead_m(0.5) < lookahead_m(1.0)


def test_direction_must_be_forwards_or_backwards() -> None:
    track = generate_track(0, TRACK)
    with pytest.raises(ValueError):
        Expert(track, CAR, direction=0)


def test_centred_car_drives_almost_straight_and_fast() -> None:
    track = generate_track(0, TRACK)
    x, y, heading = track.pose_at(0.0)
    state = CarState(x_m=x, y_m=y, heading_rad=heading, speed_mps=1.0)
    cmd = Expert(track, CAR).command(state, track.locate(x, y))
    assert abs(cmd.steering) < 0.35
    assert cmd.speed > 0.9


def test_car_left_of_centre_steers_right_and_the_reverse() -> None:
    """Positive steering is left, so a car on the left of the road must steer negative."""
    track = generate_track(0, TRACK)
    x, y, heading = track.pose_at(0.0)
    for left_m, expected_sign in ((0.15, -1), (-0.15, 1)):
        px = x - left_m * math.sin(heading)
        py = y + left_m * math.cos(heading)
        state = CarState(x_m=px, y_m=py, heading_rad=heading, speed_mps=1.0)
        cmd = Expert(track, CAR).command(state, track.locate(px, py))
        assert cmd.steering * expected_sign > 0, f"{left_m=} gave steering {cmd.steering}"


def test_speed_drops_when_steering_hard() -> None:
    track = generate_track(0, TRACK)
    x, y, heading = track.pose_at(0.0)
    straight = CarState(x_m=x, y_m=y, heading_rad=heading, speed_mps=1.0)
    turned = CarState(x_m=x, y_m=y, heading_rad=heading + 0.8, speed_mps=1.0)
    expert = Expert(track, CAR)
    hard = expert.command(turned, track.locate(x, y))
    easy = expert.command(straight, track.locate(x, y))
    assert abs(hard.steering) > abs(easy.steering)
    assert hard.speed < easy.speed
    assert hard.speed > 0.0


def test_steering_and_speed_stay_within_the_car_limits() -> None:
    track = generate_track(0, TRACK)
    x, y, heading = track.pose_at(0.0)
    for turn in (-3.0, -1.5, 0.0, 1.5, 3.0):
        state = CarState(x_m=x, y_m=y, heading_rad=heading + turn, speed_mps=1.2)
        cmd = Expert(track, CAR).command(state, track.locate(x, y))
        assert -1.0 <= cmd.steering <= 1.0
        assert 0.0 <= cmd.speed <= CAR.max_speed_mps


@pytest.mark.parametrize("direction", (1, -1))
def test_expert_completes_two_laps_on_every_acceptance_seed(direction: int) -> None:
    """The M4 acceptance check: 2 laps on 50 of 50 seeds, both directions, under 0.10 m."""
    failures = []
    worst_overall = 0.0
    for seed in ACCEPTANCE_SEEDS:
        laps, worst, off = drive(seed, direction)
        worst_overall = max(worst_overall, worst)
        if laps < TARGET_LAPS or off or worst > MAX_CENTER_ERROR_M:
            failures.append(f"seed {seed}: laps {laps}, worst {worst:.3f} m, off_track {off}")
    assert not failures, "\n".join(failures)
    assert worst_overall <= MAX_CENTER_ERROR_M


def test_expert_still_follows_the_track_with_command_delay() -> None:
    """PLAN.md reports the prototype coping with 0.15 s of delay. Check a sample of seeds."""
    for seed in (0, 7, 23, 49):
        for direction in (1, -1):
            laps, worst, off = drive(seed, direction, delay_s=0.15)
            assert laps >= TARGET_LAPS and not off, f"{seed=} {direction=} {laps=} {off=}"
            assert worst <= MAX_CENTER_ERROR_M, f"{seed=} {direction=} worst {worst:.3f} m"


@pytest.mark.parametrize("direction", [1, -1])
def test_reverse_driver_stays_on_the_road(direction: int) -> None:
    for seed in range(5):
        track = generate_track(seed, TRACK)
        world = World(track, CAR, CAMERA, TRACK)
        world.reset(direction=direction)
        driver = ReverseDriver(track, CAR, direction)
        for _ in range(400):  # 20 s, about 10 m
            world.apply(driver.command(world.state, world.position))
            world.advance(0.05)
            assert abs(world.center_error_m) < 0.05
        assert world.laps.distance_m < -9.0
