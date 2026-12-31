from pathlib import Path

import numpy as np
import pytest
import torch

from car.config import CONFIG_DIR, CameraConfig, CarConfig, TrackConfig, load_config
from car.drive import control_step
from car.interfaces import Command, Frame
from car.policy import load_network_policy, speed_for_steering
from ml.dataset import load_run, load_samples
from ml.model import PilotNet
from sim.track import generate_track
from sim.world import World
from tools.generate import generate

CAMERA = load_config(CameraConfig, CONFIG_DIR / "camera.yaml")
CAR = load_config(CarConfig, CONFIG_DIR / "car.yaml")
CPU = torch.device("cpu")


def test_speed_drops_with_steering_and_respects_the_limit() -> None:
    assert speed_for_steering(0.0, 1.2) == pytest.approx(1.2)
    assert speed_for_steering(-1.0, 1.2) == speed_for_steering(1.0, 1.2) == pytest.approx(0.6)
    assert speed_for_steering(0.0, 0.5) == 0.5


def test_driving_and_training_give_the_network_the_same_input(tmp_path: Path) -> None:
    """The same recorded image must give the same steering through both code paths."""
    torch.manual_seed(0)
    model = PilotNet().eval()
    torch.save(model.state_dict(), tmp_path / "weights.pt")
    generate("val", 5, tmp_path / "val", noise_std=0.05)
    images, _ = load_samples(tmp_path / "val", "val", CAMERA)
    with torch.no_grad():
        expected = model(torch.from_numpy(images[3:4])).item()

    [path] = (tmp_path / "val").iterdir()
    policy = load_network_policy(tmp_path / "weights.pt", CAMERA, CAR, CPU)
    command = policy(Frame(image=load_run(path).image(3), t=0.0))
    assert command.steering == pytest.approx(expected, abs=1e-6)
    assert command.speed == pytest.approx(speed_for_steering(expected, 1.2))


def test_control_step_acts_on_the_image_it_read() -> None:
    track_config = load_config(TrackConfig, CONFIG_DIR / "track.yaml")
    world = World(generate_track(0, track_config), CAR, CAMERA, track_config)
    seen = []

    def policy(frame: Frame) -> Command:
        seen.append(frame)
        return Command(0.5, 1.0)

    frame, command = control_step(world, world, policy)
    world.advance(0.5)
    assert seen[0] is frame and np.any(frame.image)
    assert command == Command(0.5, 1.0)
    assert world.state.speed_mps > 0.5 and world.state.steer_rad > 0
