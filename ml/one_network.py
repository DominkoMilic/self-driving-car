"""Experiment: one network that parks all three ways, instead of three sets of small ones.

It learns by copying the finished car (ml/one_car.py). First that car drives and shows its commands.
Then the new network drives, and the finished car says what it would have done there (DAgger).

Besides the inputs of ml/park.py, it is told the way to park and the number of the move.

Usage: uv run python -m ml.one_network train                       # writes runs/one-network-<time>/
       uv run python -m ml.one_network test NPZ --lots 35000 1000  # against the finished car
"""

import argparse
import json
import math
import os
import time
from concurrent.futures import Executor, ProcessPoolExecutor
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from car.config import ParkingConfig
from ml.dataset import git_commit
from ml.evaluate_parking import FINAL_NEW_LOTS_FROM, NEW_LOTS_FROM
from ml.one_car import OneCar, _config, mixed_lot, test
from ml.park import DEAD_ZONE_MPS, INPUTS, OUTPUTS, SPEED_MPS, Policy, commands
from sim.parking import WAYS

MOVES = 3
ALL_INPUTS = INPUTS + len(WAYS) + MOVES
HIDDEN = 64
ROUNDS = 6  # in round 0 the finished car drives
LOTS = 1600  # in every round, from the seeds for training
EPOCHS = 12
BATCH = 4096
CHUNK = 80


def all_inputs(inputs: np.ndarray, way: str, move: np.ndarray) -> np.ndarray:
    ways = np.tile([float(w == way) for w in WAYS], (len(inputs), 1))
    return np.hstack([inputs, ways, np.eye(MOVES)[np.minimum(move, MOVES - 1)]])


def drive_with(network: dict[str, np.ndarray], way: str) -> Policy:
    def policy(
        inputs: np.ndarray, move: np.ndarray, _: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        neurons = np.tanh(all_inputs(inputs, way, move) @ network["first"] + network["first_bias"])
        out = np.tanh(neurons @ network["second"] + network["second_bias"])
        speed = out[:, 1] * SPEED_MPS
        return out[:, 0], np.where(np.abs(speed) < DEAD_ZONE_MPS, 0.0, speed)

    return policy


def with_network(network: dict[str, np.ndarray]) -> OneCar:
    """The finished car with one network in place of its three."""
    return replace(OneCar.load(), policy=_Policies(network))


class _Policies:
    """A class and not a function, because it is sent to other processes."""

    def __init__(self, network: dict[str, np.ndarray]) -> None:
        self.network = network

    def __call__(self, way: str, count: int) -> Policy:
        return drive_with(self.network, way)


def collect(network: dict[str, np.ndarray] | None, seeds: list[int]) -> tuple[np.ndarray, ...]:
    """What the driver saw, and what the finished car would do there."""
    teacher = OneCar.load()
    seen: list[np.ndarray] = []
    shown: list[np.ndarray] = []

    def watched(way: str, count: int) -> Policy:
        weights = np.repeat(teacher.networks[way][None], count, axis=0)
        student = drive_with(network, way) if network else None

        def policy(
            inputs: np.ndarray, move: np.ndarray, moving: np.ndarray
        ) -> tuple[np.ndarray, np.ndarray]:
            steering, speed = commands(weights, inputs, teacher.hidden, move)
            seen.append(all_inputs(inputs, way, move)[moving].astype(np.float32))
            shown.append(np.stack([steering, speed / SPEED_MPS], axis=1)[moving].astype(np.float32))
            return student(inputs, move, moving) if student else (steering, speed)

        return policy

    lots = [mixed_lot(seed, _config(ParkingConfig)) for seed in seeds]
    replace(teacher, policy=watched).park(lots, seeds, refuse=False)
    return np.concatenate(seen), np.concatenate(shown)


def collect_all(
    network: dict[str, np.ndarray] | None, seeds: range, pool: Executor
) -> tuple[np.ndarray, ...]:
    chunks = [list(seeds[i : i + CHUNK]) for i in range(0, len(seeds), CHUNK)]
    parts = list(pool.map(collect, [network] * len(chunks), chunks))
    return tuple(np.concatenate(part) for part in zip(*parts, strict=True))


def fit(model: torch.nn.Sequential, seen: np.ndarray, shown: np.ndarray, rate: float) -> float:
    x, y = torch.from_numpy(seen), torch.from_numpy(shown)
    steps = EPOCHS * math.ceil(len(x) / BATCH)
    optimizer = torch.optim.Adam(model.parameters(), lr=rate)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=rate / 50)
    loss = torch.zeros(())
    for _ in range(EPOCHS):
        order = torch.randperm(len(x))
        for i in range(0, len(x), BATCH):
            rows = order[i : i + BATCH]
            loss = torch.nn.functional.smooth_l1_loss(model(x[rows]), y[rows], beta=0.1)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
    with torch.no_grad():
        return float((model(x) - y).abs().mean())


def weights_of(model: torch.nn.Sequential) -> dict[str, np.ndarray]:
    first, second = model[0], model[2]
    return {
        "first": first.weight.detach().numpy().T.astype(float),
        "first_bias": first.bias.detach().numpy().astype(float),
        "second": second.weight.detach().numpy().T.astype(float),
        "second_bias": second.bias.detach().numpy().astype(float),
    }


def train(run_dir: Path, pool: Executor) -> None:
    torch.manual_seed(0)
    model = torch.nn.Sequential(
        torch.nn.Linear(ALL_INPUTS, HIDDEN),
        torch.nn.Tanh(),
        torch.nn.Linear(HIDDEN, OUTPUTS),
        torch.nn.Tanh(),
    )
    run_dir.mkdir(parents=True)
    count = sum(p.numel() for p in model.parameters())
    info = {"hidden": HIDDEN, "rounds": ROUNDS, "lots": LOTS, "weights": count, "epochs": EPOCHS}
    info["git_commit"] = git_commit()

    def save() -> None:
        (run_dir / "config.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

    save()
    began = time.monotonic()
    data: list[tuple[np.ndarray, ...]] = []
    network = None
    for i in range(ROUNDS):
        data.append(collect_all(network, range(i * LOTS, (i + 1) * LOTS), pool))
        seen, shown = (np.concatenate(part) for part in zip(*data, strict=True))
        error = fit(model, seen, shown, 3e-3)
        network = weights_of(model)
        np.savez(run_dir / f"round-{i}.npz", **network)
        report = test(with_network(network), 11_000, 400, pool)
        print(
            f"round {i}: {len(seen)} examples, mean error {error:.4f}, "
            f"parked {report['parked']} of 400, touched {report['touched']}, {report['ends']}",
            flush=True,
        )
        with (run_dir / "rounds.jsonl").open("a") as file:
            file.write(json.dumps({"examples": len(seen), "error": error, **report}) + "\n")
    info["seconds"] = round(time.monotonic() - began)
    save()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    todo = parser.add_subparsers(dest="command", required=True)
    todo.add_parser("train")
    tester = todo.add_parser("test")
    tester.add_argument("network", type=Path, help="a round-<n>.npz")
    tester.add_argument("--lots", type=int, nargs=2, metavar=("FIRST", "COUNT"), required=True)
    args = parser.parse_args()
    with ProcessPoolExecutor(os.cpu_count(), mp_context=get_context("spawn")) as pool:
        if args.command == "train":
            train(Path("runs") / f"one-network-{time.strftime('%Y%m%d-%H%M%S')}", pool)
            return
        first, count = args.lots
        if first < NEW_LOTS_FROM or first + 1.2 * count > FINAL_NEW_LOTS_FROM:
            raise SystemExit(f"lots between {NEW_LOTS_FROM} and {FINAL_NEW_LOTS_FROM}, please")
        cars = {
            "three networks": OneCar.load(),
            "one network": with_network(dict(np.load(args.network))),
        }
        reports = {name: test(car, first, count, pool) for name, car in cars.items()}
    for name, report in reports.items():
        print(name, {k: v for k, v in report.items() if k not in ("failed", "groups")})
        for group, ends in report["groups"].items():
            print(f"  {group}: {ends}")
    path = args.network.with_name(f"test-{first}-{count}.json")
    path.write_text(json.dumps(reports, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
