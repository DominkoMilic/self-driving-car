"""Build the replay page from saved training and evolution runs.

Usage: uv run python -m tools.build_replay        then open runs/replay/index.html

The page only plays back what the Python simulator recorded. Drives that were not saved during
training (the network after every training round, and the best car of every generation on the
same tracks) are driven here first.
"""

import argparse
import base64
import csv
import gzip
import json
import math
import os
import shutil
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np
import torch

from car.config import (
    CONFIG_DIR,
    CameraConfig,
    CarConfig,
    EvolveConfig,
    TrackConfig,
    load_config,
)
from car.policy import load_network_policy
from ml.dataset import git_commit
from ml.evaluate import Drive, drive, expert_policy
from ml.evolve import LAPS, read_stats, score
from sim.expert import Expert
from sim.track import generate_track
from sim.world import World

WEB = Path(__file__).resolve().parent.parent / "web"
# Validation tracks that neither learning nor the M7 driving test used.
SHOWCASE = [(10_200, 1), (10_201, -1), (10_202, 1), (10_203, -1), (10_204, 1)]
TRACK_POINTS = 300
HEADING_STEP_RAD = 0.002
STEERING_STEPS = 127


def drive_showcase(weights: str | None) -> list[Drive]:
    """One lap on every showcase track. Without weights, the automatic driver drives."""
    torch.set_num_threads(1)
    car = load_config(CarConfig, CONFIG_DIR / "car.yaml")
    camera = load_config(CameraConfig, CONFIG_DIR / "camera.yaml")
    track_config = load_config(TrackConfig, CONFIG_DIR / "track.yaml")
    drives = []
    for seed, direction in SHOWCASE:
        track = generate_track(seed, track_config)
        world = World(track, car, camera, track_config, network_rows_only=True)
        if weights is None:
            policy = expert_policy(world, Expert(track, car, direction))
        else:
            policy = load_network_policy(Path(weights), camera, car, torch.device("cpu"))
        drives.append(drive(world, policy, seed, direction, LAPS))
    return drives


class Steps:
    """Packs paths into 4 bytes per control step, with positions exact to 1 mm.

    x, y (mm) and heading are stored as changes of the change from step to step, which are
    small and compress well. Values are rounded before taking differences, so rounding errors
    do not add up. The four columns are stored one after the other.
    """

    def __init__(self) -> None:
        self._parts: list[np.ndarray] = []
        self._count = 0

    def add(self, d: dict[str, Any]) -> list[int]:
        """Return [first step, number of steps, start x, start y, start heading]."""
        columns = [
            np.round(np.array(d["x"]) * 1000),
            np.round(np.array(d["y"]) * 1000),
            np.round(np.array(d["heading"]) / HEADING_STEP_RAD),
        ]
        start = [int(c[0]) for c in columns]
        changes = [np.diff(np.diff(c, prepend=c[0]), prepend=0) for c in columns]
        changes.append(np.round(np.clip(d["steering"], -1, 1) * STEERING_STEPS))
        table = np.column_stack(changes)
        if np.abs(table).max() > 127:
            raise ValueError("a step is too large to be packed")
        first = self._count
        self._parts.append(table.astype(np.int8))
        self._count += len(table)
        return [first, len(table), *start]

    def tobytes(self) -> bytes:
        return np.concatenate(self._parts).T.tobytes()


def unpack(steps: bytes, position: list[int]) -> np.ndarray:
    """Columns x, y, heading, steering of one drive. web/app.js does the same."""
    first, count, *start = position
    columns = np.frombuffer(steps, dtype=np.int8).reshape(4, -1)
    table = columns[:, first : first + count].astype(int).T
    path = np.cumsum(np.cumsum(table[:, :3], axis=0), axis=0) + start
    return np.column_stack((path * [0.001, 0.001, HEADING_STEP_RAD], table[:, 3] / STEERING_STEPS))


class Builder:
    def __init__(self, evolve_config: EvolveConfig, track_config: TrackConfig) -> None:
        self.steps = Steps()
        self.tracks: dict[int, dict[str, Any]] = {}
        self._evolve_config = evolve_config
        self._track_config = track_config

    def pack(self, d: dict[str, Any]) -> dict[str, Any]:
        """The parts of one drive that the page shows."""
        if d["seed"] not in self.tracks:
            track = generate_track(d["seed"], self._track_config)
            every = len(track.centerline) // TRACK_POINTS
            points = np.round(track.centerline[::every] * 1000).astype(int)
            self.tracks[d["seed"]] = {
                "length": round(track.length_m, 3),
                "points": points.ravel().tolist(),
            }
        fields = {k: v for k, v in d.items() if k != "score"}
        return {
            "track": d["seed"],
            "direction": d["direction"],
            "end": d["end"],
            "score": round(
                score(Drive(**fields), self._evolve_config, self._track_config.road_width_m), 1
            ),
            "distance": d["distance_m"],
            "center": round(float(np.mean(np.abs(d["center_error"]))), 4),
            "path": self.steps.add(d),
        }

    def entry(self, drives: list[Drive]) -> dict[str, Any]:
        packed = [self.pack(asdict(d)) for d in drives]
        return {"score": round(sum(d["score"] for d in packed) / len(packed), 1), "drives": packed}


def build(evolution: Path, training: Path, output: Path) -> None:
    info = json.loads((evolution / "config.json").read_text(encoding="utf-8"))
    evolve_config = EvolveConfig(**info["evolve"])
    track_config = load_config(TrackConfig, CONFIG_DIR / "track.yaml")
    camera = load_config(CameraConfig, CONFIG_DIR / "camera.yaml")
    car = load_config(CarConfig, CONFIG_DIR / "car.yaml")
    builder = Builder(evolve_config, track_config)

    best_files = sorted((evolution / "best").glob("*.pt"))
    round_files = sorted((training / "epochs").glob("*.pt"))
    jobs = [None, *map(str, best_files), *map(str, round_files)]
    print(f"driving {len(jobs)} cars on {len(SHOWCASE)} tracks")
    with ProcessPoolExecutor(os.cpu_count() or 1, mp_context=get_context("spawn")) as pool:
        entries = [builder.entry(drives) for drives in pool.map(drive_showcase, jobs)]
    split = 1 + len(best_files)

    generations = []
    for path in sorted((evolution / "drives").glob("*.json.gz")):
        with gzip.open(path, "rt", encoding="utf-8") as file:
            saved = json.load(file)
        cars = [
            {
                "score": round(c["score"], 1),
                "parents": c["parents"],
                "drives": [builder.pack(d) for d in c["drives"]],
            }
            for c in saved["cars"]
        ]
        generations.append({"cars": cars, "expert": [builder.pack(d) for d in saved["expert"]]})
    with (training / "metrics.csv").open(newline="", encoding="utf-8") as file:
        errors = [round(float(row["val_mae"]), 4) for row in csv.DictReader(file)]

    data = {
        "git_commit": git_commit(),
        "runs": [evolution.name, training.name],
        "period": 1 / car.control_rate_hz,
        "headingStep": HEADING_STEP_RAD,
        "steeringSteps": STEERING_STEPS,
        "road": {
            "width": track_config.road_width_m,
            "edge": track_config.edge_line_width_m,
            "center": track_config.center_line_width_m,
            "dash": track_config.center_dash_m,
            "gap": track_config.center_gap_m,
        },
        "camera": {
            "height": camera.height_m,
            "forward": camera.forward_offset_m,
            "pitch": camera.pitch_down_rad,
            "focal": camera.image_width_px / 2 / math.tan(camera.horizontal_fov_rad / 2),
            "width": camera.image_width_px,
            "rows": camera.image_height_px,
            "crop": [camera.crop_top_row, camera.crop_end_row],
        },
        "tracks": builder.tracks,
        "stats": [
            {k: round(row[k], 1) for k in ("best", "mean", "expert", "finished_runs", "runs")}
            for row in read_stats(evolution / "stats.csv")
        ],
        "generations": generations,
        "showcase": {
            "expert": entries[0],
            "evolution": entries[1:split],
            "training": entries[split:],
            "trainingError": errors,
        },
    }
    output.mkdir(parents=True, exist_ok=True)
    for name in ("index.html", "style.css", "app.js"):
        shutil.copy(WEB / name, output / name)
    text = (
        "// Made by tools/build_replay.py. Gzip data as base64, so the page also opens from disk.\n"
    )
    text += (
        f'const REPLAY_META = "{pack_text(json.dumps(data, separators=(",", ":")).encode())}";\n'
    )
    text += f'const REPLAY_STEPS = "{pack_text(builder.steps.tobytes())}";\n'
    (output / "data.js").write_text(text, encoding="utf-8")
    print(f"saved {output}/index.html, data {len(text) / 1e6:.1f} MB")


def pack_text(content: bytes) -> str:
    return base64.b64encode(gzip.compress(content, mtime=0)).decode("ascii")


def latest(runs_dir: Path, pattern: str) -> Path:
    found = sorted(runs_dir.glob(pattern))
    if not found:
        raise SystemExit(f"no {runs_dir}/{pattern} found")
    return found[-1].parent


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--evolution", type=Path, help="default: the latest evolution run")
    parser.add_argument("--training", type=Path, help="default: the latest training run")
    parser.add_argument("--output", type=Path, default=Path("runs/replay"))
    args = parser.parse_args()
    build(
        args.evolution or latest(Path("runs"), "evolve-*/last.npz"),
        args.training or latest(Path("runs"), "train-*/last.pt"),
        args.output,
    )


if __name__ == "__main__":
    main()
