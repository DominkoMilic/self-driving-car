"""Policies: they turn what the car sees into a command."""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import onnxruntime
import torch

from car.config import CameraConfig, CarConfig
from car.interfaces import Command, Frame
from car.preprocess import preprocess
from ml.model import load_model

Policy = Callable[[Frame], Command]

# Slow down in bends. Both values are from PLAN.md (M4) and are absolute, not fractions
# of the configured top speed; the result is clamped to `max_speed_mps` anyway.
SPEED_BASE_MPS = 1.2
SPEED_DROP_MPS = 0.6


def speed_for_steering(steering: float, max_speed_mps: float) -> float:
    """The speed rule shared by the expert and the network, which only predicts steering."""
    return max(min(SPEED_BASE_MPS - SPEED_DROP_MPS * abs(steering), max_speed_mps), 0.0)


def network_input(frame: Frame, camera: CameraConfig) -> np.ndarray:
    """The camera image as the network expects it: 1 x 3 x height x width, uint8."""
    image = preprocess(frame.image, camera).transpose(2, 0, 1)
    return np.ascontiguousarray(image)[None]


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
        batch = torch.from_numpy(network_input(frame, self._camera)).to(self._device)
        with torch.no_grad():
            steering = float(self._model(batch)[0])
        return Command(steering, speed_for_steering(steering, self._car.max_speed_mps))


class OnnxPolicy:
    """Drives with an exported network. Needs onnxruntime, but not PyTorch's model code."""

    def __init__(self, path: Path, camera: CameraConfig, car: CarConfig) -> None:
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 1  # fastest for one small image
        self._session = onnxruntime.InferenceSession(
            str(path), options, providers=["CPUExecutionProvider"]
        )
        self._input_name = self._session.get_inputs()[0].name
        self._camera = camera
        self._car = car

    def __call__(self, frame: Frame) -> Command:
        batch = network_input(frame, self._camera)
        steering = float(self._session.run(None, {self._input_name: batch})[0][0])
        return Command(steering, speed_for_steering(steering, self._car.max_speed_mps))


def load_network_policy(
    weights: Path, camera: CameraConfig, car: CarConfig, device: torch.device
) -> Policy:
    """Load PyTorch weights (.pt) or an exported network (.onnx, always on the processor)."""
    if weights.suffix == ".onnx":
        return OnnxPolicy(weights, camera, car)
    return NetworkPolicy(load_model(weights), camera, car, device)
