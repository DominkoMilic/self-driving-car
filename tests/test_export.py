from pathlib import Path

import numpy as np
import pytest
import torch

from car.config import CONFIG_DIR, CameraConfig, CarConfig, load_config
from car.interfaces import Frame
from car.policy import OnnxPolicy, load_network_policy
from ml.evaluate import drive, make_world, network_cost
from ml.export import MAX_DIFFERENCE, export, largest_difference
from ml.model import PilotNet, TinyNet

CAMERA = load_config(CameraConfig, CONFIG_DIR / "camera.yaml")
CAR = load_config(CarConfig, CONFIG_DIR / "car.yaml")
CPU = torch.device("cpu")


def save(model: torch.nn.Module, folder: Path) -> tuple[Path, Path]:
    weights, exported = folder / "best.pt", folder / "best.onnx"
    torch.save(model.state_dict(), weights)
    export(weights, exported)
    return weights, exported


@pytest.mark.parametrize("make", [lambda: PilotNet(0.5), PilotNet, TinyNet])
def test_exported_network_gives_the_same_steering(make, tmp_path: Path) -> None:
    torch.manual_seed(0)
    weights, exported = save(make(), tmp_path)
    images = np.random.default_rng(0).integers(0, 256, (20, 3, 66, 200), dtype=np.uint8)
    assert largest_difference(weights, exported, images) < MAX_DIFFERENCE
    assert network_cost(exported)["weights"] == network_cost(weights)["weights"]


def test_difference_is_found_when_the_networks_differ(tmp_path: Path) -> None:
    torch.manual_seed(0)
    _, exported = save(PilotNet(0.5), tmp_path)
    torch.save(PilotNet(0.5).state_dict(), tmp_path / "other.pt")
    images = np.random.default_rng(0).integers(0, 256, (5, 3, 66, 200), dtype=np.uint8)
    assert largest_difference(tmp_path / "other.pt", exported, images) > MAX_DIFFERENCE


def test_onnx_policy_drives_like_the_pytorch_policy(tmp_path: Path) -> None:
    torch.manual_seed(0)
    weights, exported = save(PilotNet(0.5), tmp_path)
    policy = load_network_policy(exported, CAMERA, CAR, CPU)
    assert isinstance(policy, OnnxPolicy)
    image = np.random.default_rng(1).integers(0, 256, (240, 320, 3), dtype=np.uint8)
    frame = Frame(image, 0.0)
    expected = load_network_policy(weights, CAMERA, CAR, CPU)(frame)
    assert policy(frame).steering == pytest.approx(expected.steering, abs=MAX_DIFFERENCE)
    assert policy(frame).speed == pytest.approx(expected.speed, abs=MAX_DIFFERENCE)


def test_drive_reports_an_emergency_stop() -> None:
    world = make_world(10_100, 1, False)

    def broken_policy(frame: Frame):
        raise RuntimeError("no network")

    assert drive(world, broken_policy, 10_100, 1, use_safety=True).end == "emergency stop"
