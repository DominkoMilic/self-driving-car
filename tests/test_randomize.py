import numpy as np
import pytest

from car.config import CONFIG_DIR, RandomizeConfig, load_config
from car.interfaces import Command
from car.preprocess import preprocess
from ml.evaluate import make_world, nominal_conditions
from sim.randomize import Effects, ImageEffects, Shadow, draw_shadows, randomize
from sim.track import generate_track
from sim.world import World

NOMINAL = nominal_conditions()
RANGES = load_config(RandomizeConfig, CONFIG_DIR / "randomize.yaml")


def world_with(effects: Effects) -> World:
    track = generate_track(0, NOMINAL.track)
    return World(track, NOMINAL.car, NOMINAL.camera, NOMINAL.track, effects=effects)


def test_same_run_same_conditions_and_other_runs_differ() -> None:
    assert randomize(NOMINAL, RANGES, 5, 1) == randomize(NOMINAL, RANGES, 5, 1)
    assert randomize(NOMINAL, RANGES, 5, 1) != randomize(NOMINAL, RANGES, 5, -1)
    assert randomize(NOMINAL, RANGES, 5, 1) != randomize(NOMINAL, RANGES, 6, 1)


def test_conditions_stay_in_the_ranges_and_use_them() -> None:
    chosen = [randomize(NOMINAL, RANGES, seed, 1) for seed in range(300)]
    checks = {
        RANGES.camera_height_scale: [c.camera.height_m / NOMINAL.camera.height_m for c in chosen],
        RANGES.camera_pitch_offset_rad: [
            c.camera.pitch_down_rad - NOMINAL.camera.pitch_down_rad for c in chosen
        ],
        RANGES.camera_fov_scale: [
            c.camera.horizontal_fov_rad / NOMINAL.camera.horizontal_fov_rad for c in chosen
        ],
        RANGES.extra_command_delay_s: [
            c.car.command_delay_s - NOMINAL.car.command_delay_s for c in chosen
        ],
        RANGES.steer_lag_scale: [c.car.steer_lag_s / NOMINAL.car.steer_lag_s for c in chosen],
        RANGES.steer_offset_rad: [
            c.effects.steering_offset * NOMINAL.car.max_steer_rad for c in chosen
        ],
        RANGES.contrast: [c.effects.contrast for c in chosen],
        RANGES.noise: [c.effects.noise for c in chosen],
    }
    for (low, high), values in checks.items():
        assert low - 1e-9 <= min(values) < low + 0.05 * (high - low)
        assert high - 0.05 * (high - low) < max(values) <= high + 1e-9
    assert {len(c.effects.shadows) for c in chosen} == set(range(5))
    for c in chosen:  # lines must stay visible on the floor
        assert min(c.track.line_rgb) > max(c.track.floor_rgb)


def test_default_effects_change_nothing() -> None:
    plain = World(generate_track(0, NOMINAL.track), NOMINAL.car, NOMINAL.camera, NOMINAL.track)
    np.testing.assert_array_equal(world_with(Effects()).read().image, plain.read().image)


def test_steering_offset_turns_a_car_that_is_told_to_go_straight() -> None:
    turned = []
    for offset in (-0.08, 0.08):
        world = world_with(Effects(steering_offset=offset))
        heading = world.state.heading_rad
        world.apply(Command(steering=0.0, speed=1.0))
        world.advance(1.0)
        turned.append(world.state.heading_rad - heading)
    assert turned[0] < -0.05 and turned[1] > 0.05  # positive is left


def test_shadow_darkens_only_its_stripe() -> None:
    size = round(NOMINAL.track.world_size_m * NOMINAL.track.texture_px_per_m)
    texture = np.full((size, size, 3), 100, dtype=np.uint8)
    # Along the x direction at y = 1 m, which is above the middle of the image
    draw_shadows(texture, (Shadow(0.0, 1.0, 0.0, 0.5, 0.4),), NOMINAL.track)
    row = size // 2 - NOMINAL.track.texture_px_per_m
    assert (texture[row] == 60).all()
    assert (texture[size // 2] == 100).all()
    assert (texture[size // 2 + NOMINAL.track.texture_px_per_m] == 100).all()


def test_noise_has_the_chosen_strength_and_changes_with_every_image() -> None:
    effects = ImageEffects(Effects(noise=8.0), 240, 320)
    grey = np.full((240, 320, 3), 128, dtype=np.uint8)
    first, second = effects.apply(grey), effects.apply(grey)
    assert first.std() == pytest.approx(8.0, rel=0.05)
    assert (first != second).mean() > 0.5


@pytest.mark.parametrize("seed", [10_100, 10_101])
def test_network_rows_only_gives_the_same_input_with_effects(seed: int) -> None:
    whole, part = (make_world(seed, 1, True, network_rows_only=only) for only in (False, True))
    for _ in range(3):
        images = [preprocess(w.read().image, NOMINAL.camera) for w in (whole, part)]
        np.testing.assert_array_equal(*images)
