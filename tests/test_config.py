import math
from pathlib import Path

import pytest

from car.config import (
    CONFIG_DIR,
    CameraConfig,
    CarConfig,
    EvolveConfig,
    RandomizeConfig,
    TrackConfig,
    TrainConfig,
    load_config,
)


@pytest.mark.parametrize(
    ("config_type", "filename"),
    [
        (CarConfig, "car.yaml"),
        (CameraConfig, "camera.yaml"),
        (TrackConfig, "track.yaml"),
        (RandomizeConfig, "randomize.yaml"),
        (TrainConfig, "train.yaml"),
        (EvolveConfig, "evolve.yaml"),
    ],
)
def test_every_config_file_loads(config_type: type, filename: str) -> None:
    assert isinstance(load_config(config_type, CONFIG_DIR / filename), config_type)


def test_degrees_become_radians() -> None:
    car = load_config(CarConfig, CONFIG_DIR / "car.yaml")
    randomize = load_config(RandomizeConfig, CONFIG_DIR / "randomize.yaml")
    assert car.max_steer_rad == pytest.approx(25 * math.pi / 180)
    assert randomize.camera_pitch_offset_rad == pytest.approx((-math.pi / 60, math.pi / 60))


def test_car_can_turn_tighter_than_the_track() -> None:
    car = load_config(CarConfig, CONFIG_DIR / "car.yaml")
    track = load_config(TrackConfig, CONFIG_DIR / "track.yaml")
    tightest_turn = car.wheelbase_m / math.tan(car.max_steer_rad)
    assert tightest_turn == pytest.approx(0.36, abs=0.01)
    assert tightest_turn < track.min_curve_radius_m


def test_control_period_is_a_whole_number_of_physics_steps() -> None:
    car = load_config(CarConfig, CONFIG_DIR / "car.yaml")
    steps = 1 / (car.control_rate_hz * car.physics_step_s)
    assert steps == pytest.approx(round(steps))


@pytest.mark.parametrize(
    ("old", "new", "error"),
    [
        ("seed: 0", "", ValueError),  # missing key
        ("seed: 0", "seed: 0\nsede: 1", ValueError),  # unknown key
        ("seed: 0", "seed: 0.5", TypeError),  # wrong type
        ("0.001", "1e-3", TypeError),  # PyYAML reads 1e-3 as text
        ("0.001", ".nan", TypeError),  # not a usable number
    ],
)
def test_bad_config_is_rejected(tmp_path: Path, old: str, new: str, error: type[Exception]) -> None:
    text = (CONFIG_DIR / "train.yaml").read_text(encoding="utf-8")
    path = tmp_path / "train.yaml"
    path.write_text(text.replace(old, new), encoding="utf-8")
    with pytest.raises(error, match="train.yaml"):
        load_config(TrainConfig, path)


def test_angle_without_deg_suffix_is_rejected(tmp_path: Path) -> None:
    text = (CONFIG_DIR / "car.yaml").read_text(encoding="utf-8")
    path = tmp_path / "car.yaml"
    path.write_text(text.replace("max_steer_deg", "max_steer_rad"), encoding="utf-8")
    with pytest.raises(ValueError, match="max_steer_deg"):
        load_config(CarConfig, path)
