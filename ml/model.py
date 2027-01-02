"""Networks that turn one camera image into steering."""

from pathlib import Path

import torch
from torch import nn

FIRST_LAYER = 24  # filters in the first layer of PilotNet


class PilotNet(nn.Module):
    """Input: preprocessed RGB images, N x 3 x 66 x 200, values 0 to 255.

    Output: N steering values from -1 (right) to 1 (left). Normalisation happens inside,
    so an exported model needs no extra step. `width` scales the size of every hidden layer:
    1 is the original network, 0.5 has about a quarter of its weights and 2 about four times.
    """

    def __init__(self, width: float = 1.0) -> None:
        super().__init__()
        a, b, c, d, e, f, g = (round(n * width) for n in (FIRST_LAYER, 36, 48, 64, 100, 50, 10))
        self.layers = nn.Sequential(
            nn.Conv2d(3, a, 5, stride=2),
            nn.ReLU(),
            nn.Conv2d(a, b, 5, stride=2),
            nn.ReLU(),
            nn.Conv2d(b, c, 5, stride=2),
            nn.ReLU(),
            nn.Conv2d(c, d, 3),
            nn.ReLU(),
            nn.Conv2d(d, d, 3),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(d * 1 * 18, e),
            nn.ReLU(),
            nn.Linear(e, f),
            nn.ReLU(),
            nn.Linear(f, g),
            nn.ReLU(),
            nn.Linear(g, 1),
            nn.Tanh(),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.layers(images.float() / 127.5 - 1.0).squeeze(1)


class TinyNet(nn.Module):
    """A very small network for evolution, with the same input and output as PilotNet.

    The image is reduced to 6 x 20 grey values. What remains is where the lines are, which is
    what steering needs. 977 weights instead of 252,219.
    """

    def __init__(self) -> None:
        super().__init__()
        self.reduce = nn.AvgPool2d((11, 10))
        self.hidden = nn.Linear(6 * 20, 8)
        self.output = nn.Linear(8, 1)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        grey = self.reduce(images.float().mean(1, keepdim=True) / 255.0).flatten(1)
        # Compare with the average brightness, and scale so that lines are about 1.
        contrast = 5.0 * (grey - grey.mean(1, keepdim=True))
        return torch.tanh(self.output(torch.tanh(self.hidden(contrast)))).squeeze(1)


class RoadNet(nn.Module):
    """Finds the middle of the road (car/road.py). Same images as PilotNet, half its filters.

    Output: N x `points` x 2, places on the middle of the road, metres forward and left of the
    rear axle.
    """

    def __init__(self, points: int) -> None:
        super().__init__()
        self.points = points
        sizes = [(3, 12, 5, 2), (12, 18, 5, 2), (18, 24, 5, 2), (24, 32, 3, 1), (32, 32, 3, 1)]
        layers: list[nn.Module] = []
        for before, after, kernel, stride in sizes:
            layers += [nn.Conv2d(before, after, kernel, stride=stride), nn.ReLU()]
        layers += [nn.Flatten(), nn.Linear(32 * 18, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU()]
        self.layers = nn.Sequential(*layers, nn.Linear(64, 2 * points))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.layers(images.float() / 127.5 - 1.0).reshape(-1, self.points, 2)


def load_model(path: Path) -> nn.Module:
    """Build the network that a weights file belongs to."""
    weights = torch.load(path, map_location="cpu", weights_only=True)
    if "hidden.weight" in weights:
        model = TinyNet()
    else:
        model = PilotNet(len(weights["layers.0.weight"]) / FIRST_LAYER)
    model.load_state_dict(weights)
    return model


def select_device(name: str | None = None) -> torch.device:
    """Use the named device, or the best available one: cuda, then mps, then cpu."""
    if name is not None:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
