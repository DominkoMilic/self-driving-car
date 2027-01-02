from pathlib import Path

import numpy as np
import pytest

from car.camera_geometry import floor_points
from car.config import CONFIG_DIR, CameraConfig, CarConfig, load_config
from ml.dataset import load_run
from tools.generate import generate
from tools.inspect_data import contact_sheet, project_to_image, steering_path, summary

CAR = load_config(CarConfig, CONFIG_DIR / "car.yaml")
CAMERA = load_config(CameraConfig, CONFIG_DIR / "camera.yaml")


def test_projection_reverses_the_camera() -> None:
    points, _ = floor_points(CAMERA, np.array([100.0, 150.0, 200.0]))
    for row, row_points in zip((100, 150, 200), points, strict=True):
        pixels = project_to_image(row_points, CAMERA)
        assert pixels[:, 0] == pytest.approx(np.arange(320), abs=0.01)
        assert pixels[:, 1] == pytest.approx(np.full(320, row), abs=0.01)


def test_steering_path_bends_the_right_way_and_has_the_right_reach() -> None:
    for steering in (-1.0, -0.3, 0.0, 0.3, 1.0):
        end = steering_path(steering, 0.6, CAR)[-1]
        assert np.sign(end[1]) == np.sign(steering)  # y is positive on the left
        assert np.hypot(*end) == pytest.approx(0.6)


def test_sheet_and_summary_of_a_small_dataset(tmp_path: Path) -> None:
    generate("val", 120, tmp_path / "val", noise_std=0.05)
    runs = [load_run(path) for path in sorted((tmp_path / "val").iterdir())]
    sheet = contact_sheet(runs, 7, seed=0, camera=CAMERA, car=CAR)
    assert sheet.shape == (2 * (240 + 26 + 6), 5 * (320 + 6), 3)
    text = summary(runs)
    assert "120 in 2 runs on 2 tracks" in text
    assert "seeds belong to     val\n" in text
