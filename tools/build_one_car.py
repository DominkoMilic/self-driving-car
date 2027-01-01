"""Record the finished parking car for the web page (web/, /one-car).

Usage: uv run python -m tools.build_one_car [TEST_RESULT]

The car parks in the first lots of every kind, from the seeds that are only used for showing. They
are not picked by how well it parks there. TEST_RESULT is a file that `ml.one_car test` has written.
"""

import argparse
import gzip
import json
import math
from collections import Counter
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
from ml.one_car import CAR_FILE, OneCar, mixed_lot
from tools.build_history import DATA, REPLAYS
from tools.build_parking import READING_M, Recorder, lot_data
from tools.build_replay import HEADING_STEP_RAD, STEERING_STEPS

SHOWN_FROM = 10_150
EACH = 2  # lots of every kind and way


def shown_seeds(config: ParkingConfig) -> list[int]:
    """The first lots of every kind and way, sorted by kind."""
    found: dict[tuple[str, str], list[int]] = {}
    for seed in range(SHOWN_FROM, SHOWN_FROM + 50):
        lot = mixed_lot(seed, config)
        found.setdefault((lot.kind, lot.way), []).append(seed)
    return [seed for _, seeds in sorted(found.items()) for seed in seeds[:EACH]]


def record(output: Path) -> None:
    parking = load_config(ParkingConfig, CONFIG_DIR / "parking.yaml")
    ring = load_config(DistanceRingConfig, CONFIG_DIR / "distance_ring.yaml")
    car = load_config(CarConfig, CONFIG_DIR / "car.yaml")
    scoring = load_config(EvolveParkingConfig, CONFIG_DIR / "evolve_parking.yaml")
    seeds = shown_seeds(parking)
    lots = [mixed_lot(seed, parking) for seed in seeds]
    runs = OneCar.load().park(lots, seeds)
    recorder = Recorder("any", scoring, parking.time_limit_s)
    drives = [recorder.drive(run, seed) for run, seed in zip(runs, seeds, strict=True)]
    entry = {"score": round(float(np.mean([d["score"] for d in drives])), 1), "drives": drives}
    paths = recorder.steps.tobytes()
    data: dict[str, Any] = {
        "way": "any",
        "run": "models/parking_car.npz",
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
            f"any-{seed}": {**lot_data(lot), "way": lot.way}
            for seed, lot in zip(seeds, lots, strict=True)
        },
        "population": 1,
        "numbers": [0],
        "stats": [],
        "generations": [{"cars": [{**entry, "parents": []}], "expert": []}],
        "showcase": [entry],
        "test": None,
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "one-car.json").write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    packed = gzip.compress(paths + np.concatenate(recorder.aid).tobytes(), mtime=0)
    (output / "one-car.bin").write_bytes(packed)
    print(f"saved {output}/one-car.*, ends: {dict(Counter(run.end for run in runs))}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("test", type=Path, nargs="?")
    args = parser.parse_args()
    record(REPLAYS)
    if args.test:
        result = json.loads(args.test.read_text(encoding="utf-8"))
        kept = {k: v for k, v in result.items() if k not in ("failed", "git_commit")}
        kept["weights"] = int(sum(w.size for w in OneCar.load(CAR_FILE).networks.values()))
        path = DATA.with_name("one-car.json")
        path.write_text(json.dumps(kept, indent=1) + "\n", encoding="utf-8")
        print(f"saved {path}")


if __name__ == "__main__":
    main()
