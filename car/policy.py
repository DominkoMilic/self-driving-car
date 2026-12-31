"""Policies: they turn what the car sees into a command."""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch

from car.config import CameraConfig, CarConfig
from car.interfaces import Command, Frame
from car.preprocess import preprocess
from ml.model import PilotNet

Policy = Callable[[Frame], Command]

# Slow down in bends. Both values are from PLAN.md (M4) and are absolute, not fractions
# of the configured top speed; the result is clamped to `max_speed_mps` anyway.
SPEED_BASE_MPS = 1.2
SPEED_DROP_MPS = 0.6


def speed_for_steering(steering: float, max_speed_mps: float) -> float:
    """The speed rule shared by the expert and the network, which only predicts steering."""
    return max(min(SPEED_BASE_MPS - SPEED_DROP_MPS * abs(steering), max_speed_mps), 0.0)


class NetworkPolicy:
    """Drives from camera images alone, with a trained PyTorch network."""

    def __init__(
        self, model: torch.nn.Module, camera: CameraConfig, car: CarConfig, device: torch.device
    ) -> None:
        self._model = model.to(device).eval()
        self._camera = camera
        self._car = car
        self._device = device

    def __call__(self, frame: Frame) -> Command:
        image = preprocess(frame.image, self._camera).transpose(2, 0, 1)
        batch = torch.from_numpy(np.ascontiguousarray(image)[None]).to(self._device)
        with torch.no_grad():
            steering = float(self._model(batch)[0])
        return Command(steering, speed_for_steering(steering, self._car.max_speed_mps))


def load_network_policy(
    weights: Path, camera: CameraConfig, car: CarConfig, device: torch.device
) -> NetworkPolicy:
    model = PilotNet()
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return NetworkPolicy(model, camera, car, device)
