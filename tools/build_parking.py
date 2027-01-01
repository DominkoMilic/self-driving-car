"""Record the generations of a parking evolution for the replay page (web/).

Usage: uv run python -m tools.build_parking runs/park-forwards-<time>

Every shown generation parks in the same lots at full difficulty, so they can be compared. These
lots were never used for evolution, for choosing a car or in a test. The scores on the page come
from these lots. Writes web/public/replay/parking-<way>.json and .bin.
"""

import argparse
import csv
import gzip
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np

from car.config import (
    CONFIG_DIR,
    CarConfig,
    DistanceRingConfig,
    EvolveParkingConfig,
    ParkingConfig,
    load_config,
)
from ml.evolve_parking import FULL, config_of, drive_all, setting_of
from ml.park import ParkingRun, score
from sim.parking import Box, Lot, generate_lot
from tools.build_replay import HEADING_STEP_RAD, OUTPUT, STEERING_STEPS, Steps

SHOWCASE_LOTS = list(range(10_150, 10_155))
LOTS_FOR_ALL = 2  # the view of a whole generation shows these first lots
CARS = 16  # of every generation: the best, the middle and random others
GENERATIONS = 60  # about this many are shown, evenly spread
READING_M = 0.01
ENDS = {
    "stuck": "not parked",
    "time limit": "not parked",
    "left": "left the lot",
    "outside": "not parked",
    "refused": "not parked",
}


def shown_generations(count: int, most: int = GENERATIONS) -> list[int]:
    every = max(1, math.ceil(count / most))
    return sorted({*range(0, count, every), count - 1})


def box(b: Box) -> list[float]:
    return [round(v, 4) for v in (b.x_m, b.y_m, b.heading_rad, b.half_length_m, b.half_width_m)]


def lot_data(lot: Lot) -> dict[str, Any]:
    return {
        "kind": lot.kind,
        "spaces": [box(b) for b in lot.spaces],
        "parked": [box(b) for b in lot.parked],
        "wanted": box(lot.wanted),
        "goal": [round(v, 4) for v in lot.goal],
    }


class Recorder:
    def __init__(self, way: str, config: EvolveParkingConfig, limit_s: float) -> None:
        self.way = way
        self.steps = Steps()
        self.aid: list[np.ndarray] = []
        self._aid_used = 0
        self._config = config
        self._limit_s = limit_s

    def drive(self, run: ParkingRun, lot: int) -> dict[str, Any]:
        path = {k: np.asarray(getattr(run, k)) for k in ("x", "y", "heading", "steering")}
        data: dict[str, Any] = {
            "track": f"{self.way}-{lot}",
            "direction": 1,
            "end": ENDS.get(run.end, run.end),
            "score": round(score(run, self._config, self._limit_s), 1),
            "distance": round(run.off_goal_m, 4),
            "center": 0,
            "path": self.steps.add(path),
            "aid": self._aid_used,
        }
        space = np.floor(run.spaces.ravel() / READING_M + 1e-4).astype(np.uint8)
        self.aid.append(space)
        self._aid_used += len(space)
        return data

    def entry(self, runs: list[ParkingRun]) -> dict[str, Any]:
        drives = [
            self.drive(run, lot) for run, lot in zip(runs, SHOWCASE_LOTS[: len(runs)], strict=True)
        ]
        return {"score": round(float(np.mean([d["score"] for d in drives])), 1), "drives": drives}


def chosen_cars(generation: int, count: int, best: int, most: int = CARS) -> list[int]:
    """The best car of the evolution, the middle (car 0) and random others."""
    rng = np.random.default_rng([generation, 7])
    others = [int(i) for i in rng.permutation(count) if i not in (0, best)]
    return sorted({best, 0, *others[: most - len({0, best})]})


def build(
    run_dir: Path,
    output: Path,
    name: str | None = None,
    shown: int = GENERATIONS,
    cars_shown: int = CARS,
) -> None:
    """`name` of the files without an ending. `shown`: about so many generations are recorded."""
    info = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    config, way = config_of(info), info["way"]
    parking = load_config(ParkingConfig, CONFIG_DIR / "parking.yaml")
    ring = load_config(DistanceRingConfig, CONFIG_DIR / "distance_ring.yaml")
    car = load_config(CarConfig, CONFIG_DIR / "car.yaml")
    with (run_dir / "stats.csv").open(newline="", encoding="utf-8") as file:
        stats = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(file)]
    best_weights = np.load(run_dir / "best.npz")["weights"]
    recorder = Recorder(way, config, parking.time_limit_s)
    numbers = shown_generations(len(stats), shown)
    setting = setting_of(info)
    generations, showcase = [], []
    with ProcessPoolExecutor(os.cpu_count(), mp_context=get_context("spawn")) as pool:
        for g in numbers:
            population = np.load(run_dir / "population" / f"{g:03d}.npy")
            best = int(np.flatnonzero((population == best_weights[g]).all(axis=1))[0])
            cars = chosen_cars(g, len(population), best, cars_shown)
            runs = drive_all(
                population[cars],
                SHOWCASE_LOTS[:LOTS_FOR_ALL],
                way,
                FULL,
                config.hidden,
                pool,
                setting=setting,
            )
            entries = [
                {**recorder.entry(own), "parents": [], "number": i}
                for i, own in zip(cars, runs, strict=True)
            ]
            generations.append({"cars": entries, "expert": []})
            best_runs = drive_all(
                population[best : best + 1],
                SHOWCASE_LOTS,
                way,
                FULL,
                config.hidden,
                pool,
                setting=setting,
            )
            showcase.append(recorder.entry(best_runs[0]))

    test = None
    if (run_dir / "final.json").exists():
        final = json.loads((run_dir / "final.json").read_text(encoding="utf-8"))
        test = {
            "lots": len(final["chosen car"]),
            "first": sum(r["end"] == "parked" for r in final["generation 0"]),
            "chosen": sum(r["end"] == "parked" for r in final["chosen car"]),
        }
    paths = recorder.steps.tobytes()
    data = {
        "way": way,
        "run": run_dir.name,
        "period": 1 / car.control_rate_hz,
        "headingStep": HEADING_STEP_RAD,
        "steeringSteps": STEERING_STEPS,
        "readingStep": READING_M,
        "pathBytes": len(paths),
        "aid": {
            "angles": [round(2 * math.pi * i / ring.sensors, 4) for i in range(ring.sensors)],
            "limits": list(ring.level_limits_m),
            "body": [ring.center_forward_m, ring.half_length_m, ring.half_width_m],
        },
        "lots": {
            f"{way}-{seed}": lot_data(generate_lot(seed, way, parking)) for seed in SHOWCASE_LOTS
        },
        "population": config.population,
        "numbers": numbers,
        "stats": [
            {
                "best": round(stats[g]["best"], 1),
                "mean": round(stats[g]["mean"], 1),
                "parked": int(stats[g]["parked_runs"]),
                "runs": int(stats[g]["runs"]),
            }
            for g in numbers
        ],
        "generations": generations,
        "showcase": showcase,
        "test": test,
    }
    output.mkdir(parents=True, exist_ok=True)
    meta = json.dumps(data, separators=(",", ":"))
    packed = gzip.compress(paths + np.concatenate(recorder.aid).tobytes(), mtime=0)
    name = name or f"parking-{way}"
    (output / f"{name}.json").write_text(meta, encoding="utf-8")
    (output / f"{name}.bin").write_bytes(packed)
    print(f"saved {output}/{name}.*, {(len(meta) + len(packed)) / 1e6:.1f} MB")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    build(args.run, args.output)


if __name__ == "__main__":
    main()
