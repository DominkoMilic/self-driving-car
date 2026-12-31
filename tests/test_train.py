import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from car.config import CONFIG_DIR, CameraConfig, TrainConfig, load_config
from car.preprocess import preprocess
from ml.dataset import load_run
from ml.train import (
    Data,
    baselines,
    is_finished,
    latest_unfinished_run,
    load_data,
    mirror,
    train,
)
from tools.generate import generate

CAMERA = load_config(CameraConfig, CONFIG_DIR / "camera.yaml")
CONFIG = load_config(TrainConfig, CONFIG_DIR / "train.yaml")
CPU = torch.device("cpu")


@pytest.fixture(scope="module")
def dataset(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("data") / "train"
    generate("train", 200, path, noise_std=0.05)
    return path


@pytest.fixture(scope="module")
def data(dataset: Path) -> Data:
    return load_data(dataset, "train", CAMERA)


def part(data: Data, step: int) -> Data:
    return Data(data.images[::step], data.labels[::step])


def test_loaded_samples_match_the_recorded_run(dataset: Path, data: Data) -> None:
    run = load_run(sorted(dataset.iterdir())[1])
    assert data.images.shape == (200, 3, 66, 200)
    expected = preprocess(run.image(30), CAMERA).transpose(2, 0, 1)
    assert np.array_equal(data.images[130].numpy(), expected)
    assert data.labels[130].item() == pytest.approx(run.rows[30].steering_label)


def test_tracks_of_another_split_are_refused(dataset: Path) -> None:
    with pytest.raises(ValueError, match="not a val track"):
        load_data(dataset, "val", CAMERA)


def test_mirroring_swaps_sides_and_reverses_steering() -> None:
    images = torch.arange(2 * 3 * 1 * 4).reshape(2, 3, 1, 4)
    labels = torch.tensor([0.5, -0.2])
    flipped, new_labels = mirror(images, labels, torch.tensor([True, False]))
    assert flipped[0, 0, 0].tolist() == [3, 2, 1, 0]
    assert torch.equal(flipped[1], images[1])
    assert new_labels.tolist() == pytest.approx([-0.5, -0.2])


def test_baselines_are_the_errors_of_constant_steering() -> None:
    images = torch.zeros(2, 3, 66, 200, dtype=torch.uint8)
    train_data = Data(images, torch.tensor([0.1, 0.3]))
    val_data = Data(images, torch.tensor([0.4, -0.4]))
    result = baselines(train_data, val_data, huber_delta=0.1)
    assert result["always_0"]["mae"] == pytest.approx(0.4)
    assert result["always_mean"]["mae"] == pytest.approx((0.2 + 0.6) / 2)


def test_network_can_overfit_100_images(data: Data, tmp_path: Path) -> None:
    """Part of the M6 acceptance check: proves that the training code learns."""
    small = part(data, 2)
    assert len(small.labels) == 100
    config = dataclasses.replace(
        CONFIG, batch_size=20, mirror_probability=0.0, max_epochs=60, patience=60
    )
    history = train(config, small, small, tmp_path / "run", CPU)
    assert min(m["val_mae"] for m in history) < 0.02
    assert history[0]["val_mae"] > 0.1


def test_resumed_training_equals_uninterrupted_training(data: Data, tmp_path: Path) -> None:
    small = part(data, 4)
    config = dataclasses.replace(CONFIG, batch_size=16, max_epochs=4)
    full = train(config, small, small, tmp_path / "full", CPU)
    train(config, small, small, tmp_path / "cut", CPU, stop_after=2)
    assert latest_unfinished_run(tmp_path) == tmp_path / "cut"
    resumed = train(config, small, small, tmp_path / "cut", CPU, resume=True)

    assert [m["val_loss"] for m in resumed] == [m["val_loss"] for m in full]
    for name in ("best.pt", "epochs/004.pt"):
        a = torch.load(tmp_path / "full" / name, weights_only=True)
        b = torch.load(tmp_path / "cut" / name, weights_only=True)
        assert all(torch.equal(a[key], b[key]) for key in a)
    assert latest_unfinished_run(tmp_path) is None


def test_run_folder_is_complete(data: Data, tmp_path: Path) -> None:
    config = dataclasses.replace(CONFIG, max_epochs=1)
    small = part(data, 10)
    train(config, small, small, tmp_path / "run", CPU)
    files = {str(p.relative_to(tmp_path / "run")) for p in (tmp_path / "run").rglob("*.*")}
    assert files == {
        "config.json",
        "metrics.csv",
        "curves.png",
        "best.pt",
        "last.pt",
        "epochs/000.pt",
        "epochs/001.pt",
    }
    info = json.loads((tmp_path / "run" / "config.json").read_text(encoding="utf-8"))
    assert info["git_commit"] and info["baselines"]["always_0"]["mae"] > 0


def test_training_stops_when_validation_stops_improving() -> None:
    config = dataclasses.replace(CONFIG, patience=2, max_epochs=10)
    history = [{"val_loss": loss} for loss in (3.0, 1.0, 2.0)]
    assert not is_finished(history, config)
    assert is_finished([*history, {"val_loss": 1.5}], config)
    assert is_finished([{"val_loss": 1.0 / (i + 1)} for i in range(11)], config)
