"""Train the network to copy the expert's steering from camera images.

Usage: uv run python -m ml.train [--device cpu] [--resume]

Each run is saved in runs/<run_id>/:
    config.json        settings, git commit, dataset sizes and baselines
    metrics.csv        one line per epoch; epoch 0 is the untrained network
    curves.png         the same as a chart
    best.pt            weights with the lowest validation loss
    epochs/000.pt      weights after every epoch
    last.pt            everything --resume needs
"""

import argparse
import csv
import json
import os
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn.functional import huber_loss

from car.config import CONFIG_DIR, CameraConfig, TrainConfig, load_config
from ml.dataset import git_commit, load_samples
from ml.model import PilotNet, select_device

EVALUATION_BATCH = 512
METRICS = ["epoch", "train_loss", "val_loss", "val_mae", "val_rmse", "seconds"]


@dataclass(frozen=True)
class Data:
    images: torch.Tensor  # uint8, N x 3 x height x width, kept in main memory
    labels: torch.Tensor  # float32, N


def load_data(dataset: Path, split: str, camera: CameraConfig, extra: Sequence[Path] = ()) -> Data:
    parts = [load_samples(folder, split, camera) for folder in (dataset, *extra)]
    images, labels = (np.concatenate(arrays) for arrays in zip(*parts, strict=True))
    return Data(torch.from_numpy(images), torch.from_numpy(labels))


def mirror(
    images: torch.Tensor, labels: torch.Tensor, chosen: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Swap left and right in the chosen images and reverse their steering."""
    flipped = torch.where(chosen[:, None, None, None], images.flip(3), images)
    return flipped, torch.where(chosen, -labels, labels)


def errors(predictions: torch.Tensor, labels: torch.Tensor, huber_delta: float) -> dict[str, float]:
    """Average error measures. Steering is from -1 to 1, so 0.01 is 1% of full lock."""
    difference = predictions - labels
    return {
        "loss": huber_loss(predictions, labels, delta=huber_delta).item(),
        "mae": difference.abs().mean().item(),
        "rmse": difference.square().mean().sqrt().item(),
    }


def evaluate(
    model: torch.nn.Module, data: Data, device: torch.device, huber_delta: float
) -> dict[str, float]:
    model.eval()
    with torch.no_grad():
        batches = data.images.split(EVALUATION_BATCH)
        predictions = torch.cat([model(batch.to(device)).cpu() for batch in batches])
    return errors(predictions, data.labels, huber_delta)


def baselines(train: Data, val: Data, huber_delta: float) -> dict[str, dict[str, float]]:
    """Validation errors without looking at the image: always straight, always the mean."""
    zero = torch.zeros_like(val.labels)
    mean = torch.full_like(val.labels, train.labels.mean().item())
    return {
        "always_0": errors(zero, val.labels, huber_delta),
        "always_mean": errors(mean, val.labels, huber_delta),
    }


def train_epoch(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    data: Data,
    config: TrainConfig,
    epoch: int,
    device: torch.device,
) -> float:
    """Show the network every image once. Return the average loss."""
    model.train()
    # Seeded by epoch, so a resumed run sees the same order as an uninterrupted one.
    rng = np.random.default_rng([config.seed, epoch])
    order = torch.from_numpy(rng.permutation(len(data.labels)))
    mirrored = torch.from_numpy(rng.random(len(data.labels)) < config.mirror_probability)
    total = 0.0
    for chosen in order.split(config.batch_size):
        images, labels = mirror(
            data.images[chosen].to(device),
            data.labels[chosen].to(device),
            mirrored[chosen].to(device),
        )
        loss = huber_loss(model(images), labels, delta=config.huber_delta)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item() * len(chosen)
    return total / len(order)


def train(
    config: TrainConfig,
    train_data: Data,
    val_data: Data,
    run_dir: Path,
    device: torch.device,
    *,
    resume: bool = False,
    stop_after: int | None = None,
) -> list[dict[str, float]]:
    """Train until validation stops improving. Return the metrics of every epoch.

    `stop_after` ends early after that epoch, as an interrupted cluster job would.
    """
    torch.manual_seed(config.seed)
    model = PilotNet(config.width).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    history: list[dict[str, float]] = []
    if resume:
        state = torch.load(run_dir / "last.pt", map_location=device, weights_only=True)
        if state["config"] != asdict(config):
            raise ValueError(f"{run_dir} was started with a different training config")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        history = state["history"]
    else:
        (run_dir / "epochs").mkdir(parents=True)
        info = {
            "train": asdict(config),
            "git_commit": git_commit(),
            "device": str(device),
            "torch": torch.__version__,
            "frames": {"train": len(train_data.labels), "val": len(val_data.labels)},
            "baselines": baselines(train_data, val_data, config.huber_delta),
        }
        (run_dir / "config.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")

    while not is_finished(history, config):
        epoch = len(history)
        start = time.perf_counter()
        if epoch == 0:  # the untrained network
            train_loss = evaluate(model, train_data, device, config.huber_delta)["loss"]
        else:
            train_loss = train_epoch(model, optimizer, train_data, config, epoch, device)
        val = evaluate(model, val_data, device, config.huber_delta)
        seconds = time.perf_counter() - start
        is_best = val["loss"] < min((m["val_loss"] for m in history), default=float("inf"))
        values = [epoch, train_loss, val["loss"], val["mae"], val["rmse"], seconds]
        history.append(dict(zip(METRICS, values, strict=True)))

        weights = {name: tensor.cpu() for name, tensor in model.state_dict().items()}
        save(weights, run_dir / "epochs" / f"{epoch:03d}.pt")
        if is_best:
            save(weights, run_dir / "best.pt")
        write_metrics(history, run_dir / "metrics.csv")
        state = {
            "config": asdict(config),
            "model": weights,
            "optimizer": optimizer.state_dict(),
            "history": history,
            "finished": is_finished(history, config),
        }
        save(state, run_dir / "last.pt")  # last, so an interrupted epoch is simply repeated
        print(
            f"epoch {epoch:3d}  train {train_loss:.5f}  val {val['loss']:.5f}  "
            f"val mae {val['mae']:.4f}  {seconds:.0f} s{'  best' if is_best else ''}",
            flush=True,
        )
        if epoch == stop_after:
            break
    plot_curves(history, run_dir)
    return history


def is_finished(history: list[dict[str, float]], config: TrainConfig) -> bool:
    if not history:
        return False
    losses = [m["val_loss"] for m in history]
    epochs_since_best = len(losses) - 1 - int(np.argmin(losses))
    return len(history) > config.max_epochs or epochs_since_best >= config.patience


def save(content: dict[str, Any], path: Path) -> None:
    """Write to a temporary file first, so being interrupted never leaves half a file."""
    temporary = path.with_suffix(".tmp")
    torch.save(content, temporary)
    os.replace(temporary, path)


def write_metrics(history: list[dict[str, float]], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, METRICS)
        writer.writeheader()
        writer.writerows(history)


def plot_curves(history: list[dict[str, float]], run_dir: Path) -> None:
    info = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    epochs = [m["epoch"] for m in history]
    figure, axis = plt.subplots(figsize=(8, 5), layout="constrained")
    axis.plot(epochs, [m["train_loss"] for m in history], color="#8aa4bf", label="training")
    axis.plot(epochs, [m["val_loss"] for m in history], color="#c4501b", label="validation")
    baseline = info["baselines"]["always_0"]["loss"]
    axis.axhline(baseline, color="#444444", linestyle="--", linewidth=1, label="always steer 0")
    axis.set_yscale("log")
    axis.set_xlabel("epoch (0 = untrained)")
    axis.set_ylabel("Huber loss, log scale")
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False)
    figure.savefig(run_dir / "curves.png", dpi=130)
    plt.close(figure)


def latest_unfinished_run(runs_dir: Path) -> Path | None:
    """The most recently saved run that did not reach its end, if there is one."""
    saved = sorted(runs_dir.glob("*/last.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
    for path in saved:
        if not torch.load(path, map_location="cpu", weights_only=True)["finished"]:
            return path.parent
    return None


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", type=Path, default=CONFIG_DIR / "train.yaml")
    parser.add_argument("--data", type=Path, default=Path("data"), help="holds train/ and val/")
    parser.add_argument("--extra", type=Path, nargs="*", default=[], help="more training folders")
    parser.add_argument("--width", type=float, help="size of the network, instead of the config")
    parser.add_argument("--run-dir", type=Path, help="default: a new folder in --runs-dir")
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--device", help="cuda, mps or cpu; default: the first one available")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="continue the latest unfinished run, or start a new one if there is none",
    )
    args = parser.parse_args()

    config = load_config(TrainConfig, args.config)
    if args.width is not None:
        config = replace(config, width=args.width)
    camera = load_config(CameraConfig, CONFIG_DIR / "camera.yaml")
    device = select_device(args.device)
    unfinished = latest_unfinished_run(args.runs_dir) if args.resume else None
    run_dir = unfinished or args.run_dir or args.runs_dir / time.strftime("train-%Y%m%d-%H%M%S")
    print(f"{'resuming' if unfinished else 'starting'} {run_dir} on {device}")

    train_data = load_data(args.data / "train", "train", camera, args.extra)
    val_data = load_data(args.data / "val", "val", camera)
    history = train(config, train_data, val_data, run_dir, device, resume=unfinished is not None)

    best = min(history, key=lambda m: m["val_loss"])
    print(f"\nbest epoch {best['epoch']}, validation errors on {len(val_data.labels)} frames")
    print(f"{'':14}{'loss':>9}{'mae':>9}{'rmse':>9}")
    for name, e in baselines(train_data, val_data, config.huber_delta).items():
        print(f"{name:14}{e['loss']:9.5f}{e['mae']:9.4f}{e['rmse']:9.4f}")
    print(f"{'network':14}{best['val_loss']:9.5f}{best['val_mae']:9.4f}{best['val_rmse']:9.4f}")


if __name__ == "__main__":
    main()
