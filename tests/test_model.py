from pathlib import Path

import pytest
import torch

from ml.model import PilotNet, load_model, select_device


def test_parameter_count_matches_the_plan() -> None:
    assert sum(p.numel() for p in PilotNet().parameters()) == 252_219


def test_one_bounded_steering_value_per_image() -> None:
    images = torch.randint(0, 256, (4, 3, 66, 200), dtype=torch.uint8)
    steering = PilotNet()(images)
    assert steering.shape == (4,)
    assert torch.all(steering.abs() <= 1)


def test_normalisation_is_inside_the_model() -> None:
    """Whole numbers and the same values as floats give the same steering."""
    images = torch.randint(0, 256, (2, 3, 66, 200), dtype=torch.uint8)
    model = PilotNet()
    assert torch.equal(model(images), model(images.float()))


def test_device_can_be_overridden() -> None:
    assert select_device("cpu") == torch.device("cpu")
    assert select_device().type in ("cuda", "mps", "cpu")


@pytest.mark.parametrize("width", [0.5, 1.0, 2.0])
def test_a_saved_network_is_loaded_with_its_own_size(width: float, tmp_path: Path) -> None:
    images = torch.randint(0, 256, (2, 3, 66, 200), dtype=torch.uint8)
    model = PilotNet(width)
    torch.save(model.state_dict(), tmp_path / "weights.pt")
    assert torch.equal(load_model(tmp_path / "weights.pt")(images), model(images))
