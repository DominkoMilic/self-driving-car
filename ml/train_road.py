"""Train the road finder (car/road.py) with the images of ml/road_data.py.

Usage: uv run python -m ml.train_road        # writes runs/road-<time>/, with best.pt and best.onnx
"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import huber_loss

from car.road import POINTS, SPACING_M, RoadMap
from ml.dataset import git_commit
from ml.model import RoadNet, select_device
from ml.road_data import DATA

EPOCHS = 30
BATCH = 128
RATE = 1.5e-3
HUBER_M = 0.05
DIRECTION = 2.0  # how much the direction of the road counts
# The near places decide whether the car touches something, and the far ones are hard to see
IMPORTANCE = torch.tensor([1.0 / (1.0 + i * SPACING_M) ** 2 for i in range(POINTS)])


def loss_of(found: torch.Tensor, true: torch.Tensor) -> torch.Tensor:
    each = huber_loss(found, true, delta=HUBER_M, reduction="none").sum(2)
    # A small error between two near places turns the whole road, so their direction counts too
    steps = huber_loss(found.diff(dim=1), true.diff(dim=1), delta=HUBER_M, reduction="none").sum(2)
    weight = IMPORTANCE.to(each.device)
    return (each * weight).mean() + DIRECTION * (steps * weight[1:]).mean()


def find_all(model: RoadNet, images: torch.Tensor, device: torch.device) -> torch.Tensor:
    model.eval()
    with torch.no_grad():
        return torch.cat([model(part.to(device)).cpu() for part in images.split(512)])


def errors_m(found: np.ndarray, true: np.ndarray) -> np.ndarray:
    """How far each true place is beside the road that was found, images x places."""
    return np.abs([RoadMap(f).locate(t)[1] for f, t in zip(found, true, strict=True)])


def export(model: RoadNet, path: Path) -> None:
    torch.onnx.export(
        model.cpu().eval(),
        (torch.zeros(1, 3, 66, 200, dtype=torch.uint8),),
        str(path),
        input_names=["image"],
        output_names=["road"],
        dynamo=False,
    )


def train(data: Path, run_dir: Path, device: torch.device, epochs: int = EPOCHS) -> None:
    sets = {}
    for split in ("train", "val"):
        with np.load(data / f"{split}.npz") as file:
            images = np.ascontiguousarray(file["images"].transpose(0, 3, 1, 2))
            sets[split] = [torch.from_numpy(images), torch.from_numpy(file["roads"])]
    images, roads = sets["train"]
    torch.manual_seed(0)
    model = RoadNet(POINTS).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=RATE, weight_decay=0.01)
    steps = epochs * -(-len(images) // BATCH)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 2 * RATE, total_steps=steps)
    run_dir.mkdir(parents=True)
    info = {
        "road": {"epochs": epochs, "batch": BATCH, "rate": RATE, "points": POINTS},
        "weights": sum(p.numel() for p in model.parameters()),
        "git_commit": git_commit(),
        "device": str(device),
        "frames": {name: len(s[0]) for name, s in sets.items()},
    }
    (run_dir / "config.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    side = torch.tensor([1.0, -1.0], device=device)
    rows: list[dict[str, float]] = []
    for epoch in range(epochs + 1):
        began, total = time.monotonic(), 0.0
        if epoch > 0:  # 0 is the untrained network
            model.train()
            for chosen in torch.randperm(len(images)).split(BATCH):
                x, y = images[chosen].to(device), roads[chosen].to(device)
                flip = torch.rand(len(chosen), device=device) < 0.5
                x = torch.where(flip[:, None, None, None], x.flip(3), x)
                y = torch.where(flip[:, None, None], y * side, y)
                loss = loss_of(model(x), y)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                schedule.step()
                total += loss.item() * len(chosen)
        found = find_all(model, sets["val"][0], device)
        wrong = errors_m(found.numpy(), sets["val"][1].numpy())
        rows.append(
            {
                "epoch": epoch,
                "train_loss": total / len(images),
                "val_loss": loss_of(found, sets["val"][1]).item(),
                "beside_m": float(wrong[:, 0].mean()),
                "within_1m_m": float(wrong[:, :6].mean()),
                "beyond_1m_m": float(wrong[:, 6:].mean()),
                "within_1m_p99_m": float(np.quantile(wrong[:, :6], 0.99)),
                "seconds": time.monotonic() - began,
            }
        )
        with (run_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, rows[0])
            writer.writeheader()
            writer.writerows(rows)
        if rows[-1]["val_loss"] <= min(r["val_loss"] for r in rows):
            torch.save({k: v.cpu() for k, v in model.state_dict().items()}, run_dir / "best.pt")
        print("  ".join(f"{k} {v:.4g}" for k, v in rows[-1].items()), flush=True)
    model.load_state_dict(torch.load(run_dir / "best.pt", weights_only=True))
    export(model, run_dir / "best.onnx")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--device")
    parser.add_argument("--run-dir", type=Path)
    args = parser.parse_args()
    run_dir = args.run_dir or Path("runs") / f"road-{time.strftime('%Y%m%d-%H%M%S')}"
    train(args.data, run_dir, select_device(args.device))


if __name__ == "__main__":
    main()
