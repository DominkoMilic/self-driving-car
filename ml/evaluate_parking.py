"""Parking test: one evolved car parks in lots that no evolution used.

Usage: uv run python -m ml.evaluate_parking runs/park-forwards-<time>

The best car of every generation was only the best in the 8 lots of its generation. So first the
last cars are compared in the validation lots, and the winner takes the test. Without --final-test
the test also uses validation lots. With it, the 50 final lots are used: only for a finished car.
"""

import argparse
import json
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from car.config import CONFIG_DIR, EvolveParkingConfig, ParkingConfig, load_config
from ml.evaluate import record_test_use
from ml.evolve_parking import FULL, drive_all
from ml.park import ParkingRun
from sim.parking import generate_lot

CHOICE_LOTS = range(10_000, 10_100)
VALIDATION_LOTS = range(10_100, 10_150)
FINAL_LOTS = range(20_000, 20_050)
CANDIDATES = 30  # best cars of the last generations


@dataclass(frozen=True)
class Result:
    lot: int
    kind: str
    end: str
    time_s: float
    off_goal_m: float


def results_of(runs: list[ParkingRun], lots: range, way: str) -> list[Result]:
    config = load_config(ParkingConfig, CONFIG_DIR / "parking.yaml")
    return [
        Result(lot, generate_lot(lot, way, config).kind, r.end, r.time_s, r.off_goal_m)
        for lot, r in zip(lots, runs, strict=True)
    ]


def summary(results: list[Result]) -> str:
    ends = Counter(r.end for r in results)
    lines = [f"parked {ends['parked']} of {len(results)}   hit {ends['hit']}   "]
    lines[0] += f"not parked {len(results) - ends['parked'] - ends['hit']}"
    for kind in sorted({r.kind for r in results}):
        own = [r for r in results if r.kind == kind]
        lines.append(f"  {kind}: {sum(r.end == 'parked' for r in own)} of {len(own)}")
    good = [r for r in results if r.end == "parked"]
    if good:
        times = [r.time_s for r in good]
        lines.append(f"  time {np.mean(times):.1f} s on average, {max(times):.1f} s at most")
    return "\n".join(lines)


def choose(
    run_dir: Path, way: str, hidden: int, pool: ProcessPoolExecutor, errors: bool, guarded: bool
) -> np.ndarray:
    """The car of the last generations that parks most often in the lots for choosing.

    If several park equally often, it is the quickest of them.
    """
    best = np.load(run_dir / "best.npz")["weights"]
    candidates = best[-CANDIDATES:]
    runs = drive_all(
        candidates, list(CHOICE_LOTS), way, FULL, hidden, pool, errors=errors, guarded=guarded
    )
    parked = [sum(r.end == "parked" for r in car) for car in runs]
    times = [np.mean([r.time_s for r in car]) for car in runs]
    winner = min(range(len(runs)), key=lambda i: (-parked[i], times[i]))
    generation = len(best) - len(candidates) + winner
    print(f"chosen: best car of generation {generation}, {parked[winner]} of {len(CHOICE_LOTS)}")
    return candidates[winner]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("run", type=Path)
    parser.add_argument("--final-test", metavar="REASON", help="use the final lots")
    parser.add_argument("--errors", action="store_true", help="with the errors of a real car")
    args = parser.parse_args()
    info = json.loads((args.run / "config.json").read_text(encoding="utf-8"))
    way, hidden = info["way"], EvolveParkingConfig(**info["evolve"]).hidden
    guarded = info.get("guarded", False)  # runs from before the guard drive without it
    lots = FINAL_LOTS if args.final_test else VALIDATION_LOTS
    name = "-errors" if args.errors else ""
    first = np.load(args.run / "best.npz")["weights"][0]
    with ProcessPoolExecutor(os.cpu_count(), mp_context=get_context("spawn")) as pool:
        chosen_file = args.run / "chosen.npz"
        if chosen_file.exists():
            chosen = np.load(chosen_file)["weights"]
        else:
            chosen = choose(args.run, way, hidden, pool, info.get("errors", False), guarded)
            np.savez_compressed(chosen_file, weights=chosen)
        if args.final_test:
            record_test_use(f"parking {way}{name}, {args.run.name}", args.final_test)
        pair = np.array([first, chosen])
        runs = drive_all(
            pair, list(lots), way, FULL, hidden, pool, errors=args.errors, guarded=guarded
        )
    report = {}
    for label, car in zip(("generation 0", "chosen car"), runs, strict=True):
        results = results_of(car, lots, way)
        report[label] = [asdict(r) for r in results]
        print(f"{label}: {summary(results)}")
        if label == "chosen car":
            for r in results:
                if r.end != "parked":
                    print(f"    {r}")
    path = args.run / f"{'final' if args.final_test else 'validation'}{name}.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
