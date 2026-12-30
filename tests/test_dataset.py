from pathlib import Path

import numpy as np
import pytest

from ml.dataset import RunRecorder, load_run


def record_run(path: Path, frames: int = 3) -> None:
    with RunRecorder(path, {"track_seed": 7}) as recorder:
        for i in range(frames):
            image = np.zeros((240, 320, 3), dtype=np.uint8)
            image[:] = (200, 100, 10 * i)  # mostly red
            recorder.add(
                image,
                t=0.05 * i,
                steering_label=0.1 * i,
                steering_applied=-0.2 * i,
                speed=1.0,
                center_error=0.01,
                heading_error=-0.02,
            )


def test_recorded_run_loads_with_the_same_values(tmp_path: Path) -> None:
    record_run(tmp_path / "run")
    run = load_run(tmp_path / "run")
    assert run.meta["track_seed"] == 7
    assert run.meta["git_commit"]
    assert [row.frame for row in run.rows] == [0, 1, 2]
    last = run.rows[2]
    assert (last.t, last.steering_label, last.steering_applied) == (0.1, 0.2, -0.4)
    assert (last.speed, last.center_error, last.heading_error) == (1.0, 0.01, -0.02)


def test_images_come_back_as_rgb(tmp_path: Path) -> None:
    record_run(tmp_path / "run")
    image = load_run(tmp_path / "run").image(1)
    assert image.shape == (240, 320, 3) and image.dtype == np.uint8
    assert np.all(np.abs(image.astype(int) - (200, 100, 10)) <= 3)  # JPEG is not exact


def test_existing_run_is_never_overwritten(tmp_path: Path) -> None:
    record_run(tmp_path / "run")
    with pytest.raises(FileExistsError):
        record_run(tmp_path / "run")


def test_missing_image_is_an_error(tmp_path: Path) -> None:
    record_run(tmp_path / "run")
    (tmp_path / "run" / "images" / "000001.jpg").unlink()
    with pytest.raises(ValueError, match="frame 1 is missing"):
        load_run(tmp_path / "run")
