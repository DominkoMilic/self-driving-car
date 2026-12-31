"""PilotNet: a small convolutional network that turns one camera image into steering."""

import torch
from torch import nn


class PilotNet(nn.Module):
    """Input: preprocessed RGB images, N x 3 x 66 x 200, values 0 to 255.

    Output: N steering values from -1 (right) to 1 (left). Normalisation happens inside,
    so an exported model needs no extra step.
    """

    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(3, 24, 5, stride=2),
            nn.ReLU(),
            nn.Conv2d(24, 36, 5, stride=2),
            nn.ReLU(),
            nn.Conv2d(36, 48, 5, stride=2),
            nn.ReLU(),
            nn.Conv2d(48, 64, 3),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64 * 1 * 18, 100),
            nn.ReLU(),
            nn.Linear(100, 50),
            nn.ReLU(),
            nn.Linear(50, 10),
            nn.ReLU(),
            nn.Linear(10, 1),
            nn.Tanh(),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.layers(images.float() / 127.5 - 1.0).squeeze(1)


def select_device(name: str | None = None) -> torch.device:
    """Use the named device, or the best available one: cuda, then mps, then cpu."""
    if name is not None:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
