"""Parking test: one evolved car parks in lots that no evolution used.

Usage: uv run python -m ml.evaluate_parking runs/park-forwards-<time>

The best car of every generation was only the best in the 8 lots of its generation. So first the
last cars are compared in the validation lots, and the winner takes the test. Without --final-test
the test also uses validation lots. With it, the 50 final lots are used: only for a finished car.

50 lots cannot show how reliable a car is. `--new-lots 32000 1000 --tries 3 --errors` tests it in
the 1,000 lots from seed 32,000 on, and saves a summary. There, every car has the guard and the
space finder, even if it evolved without them, so all cars take the same test.
"""

import argparse
import json
import math
import os
from collections import Counter
from concurrent.futures import Executor, ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np

from car.config import CONFIG_DIR, ParkingConfig, load_config
from ml.dataset import git_commit
from ml.evaluate import record_test_use
from ml.evolve_parking import FULL, Setting, config_of, drive_all, setting_of
from ml.park import ParkingRun
from sim.parking import generate_lot

CHOICE_LOTS = range(10_000, 10_100)
VALIDATION_LOTS = range(10_100, 10_150)
FINAL_LOTS = range(20_000, 20_050)
NEW_LOTS_FROM = 30_000
FINAL_NEW_LOTS_FROM = 40_000  # only for finished cars
MOST_REFUSED = 10  # lots for every accepted one, then the test gives up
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
    run_dir: Path, way: str, hidden: int, pool: ProcessPoolExecutor, setting: Setting
) -> np.ndarray:
    """The car of the last generations that parks most often in the lots for choosing.

    If several park equally often, it is the quickest of them.
    """
    best = np.load(run_dir / "best.npz")["weights"]
    candidates = best[-CANDIDATES:]
    runs = drive_all(candidates, list(CHOICE_LOTS), way, FULL, hidden, pool, setting=setting)
    parked = [sum(r.end == "parked" for r in car) for car in runs]
    times = [np.mean([r.time_s for r in car]) for car in runs]
    winner = min(range(len(runs)), key=lambda i: (-parked[i], times[i]))
    generation = len(best) - len(candidates) + winner
    print(f"chosen: best car of generation {generation}, {parked[winner]} of {len(CHOICE_LOTS)}")
    return candidates[winner]


def test_new_lots(
    car: np.ndarray, first: int, count: int, way: str, hidden: int, pool: Executor, setting: Setting
) -> dict[str, Any]:
    """`count` lots from seed `first` on. If the car may refuse, until it has accepted so many.

    Seeds from NEW_LOTS_FROM on are used for nothing else, except for earlier tests like this.
    """
    if first < NEW_LOTS_FROM:
        raise SystemExit(f"new lots begin at seed {NEW_LOTS_FROM}")
    runs: list[ParkingRun] = []
    while (accepted := sum(run.end != "refused" for run in runs)) < count:
        start = first + len(runs)
        seeds = list(range(start, start + math.ceil(1.1 * (count - accepted))))
        seeds = seeds if setting.refuse else seeds[: count - accepted]
        runs += drive_all(car[None], seeds, way, FULL, hidden, pool, setting=setting)[0]
        if len(runs) > MOST_REFUSED * count:
            raise SystemExit("the car refuses nearly all lots")
    counted = np.cumsum([run.end != "refused" for run in runs])
    runs = runs[: int(np.searchsorted(counted, count)) + 1]  # not one lot more than needed
    lots = range(first, first + len(runs))
    ends = Counter(run.end for run in runs)
    return {
        "first_lot": first,
        "lots": len(runs),
        "accepted": count,
        "setting": asdict(setting),
        "git_commit": git_commit(),
        "ends": dict(ends),
        "parked": ends["parked"],
        "touched": ends["hit"],
        "refused": ends["refused"],
        "parked_at_first_try": sum(r.end == "parked" and r.tries == 1 for r in runs),
        "mean_time_s": round(float(np.mean([r.time_s for r in runs if r.end != "refused"])), 1),
        "failed": [
            {"lot": lot, "end": r.end, "off_goal_m": round(r.off_goal_m, 3)}
            for lot, r in zip(lots, runs, strict=True)
            if r.end not in ("parked", "refused")
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("run", type=Path)
    parser.add_argument("--final-test", metavar="REASON", help="use the final lots")
    parser.add_argument("--errors", action="store_true", help="with the errors of a real car")
    parser.add_argument("--new-lots", type=int, nargs=2, metavar=("FIRST", "COUNT"))
    parser.add_argument("--refuse", action="store_true", help="unsure spaces, with --new-lots")
    parser.add_argument("--tries", type=int, default=1, help="only with --new-lots")
    args = parser.parse_args()
    info = json.loads((args.run / "config.json").read_text(encoding="utf-8"))
    way, hidden = info["way"], config_of(info).hidden
    setting = setting_of(info)
    driving = replace(setting, errors=args.errors)
    lots = FINAL_LOTS if args.final_test else VALIDATION_LOTS
    name = "-errors" if args.errors else ""
    first = np.load(args.run / "best.npz")["weights"][0]
    with ProcessPoolExecutor(os.cpu_count(), mp_context=get_context("spawn")) as pool:
        chosen_file = args.run / "chosen.npz"
        if chosen_file.exists():
            chosen = np.load(chosen_file)["weights"]
        else:
            chosen = choose(args.run, way, hidden, pool, setting)
            np.savez_compressed(chosen_file, weights=chosen)
        if args.new_lots:
            if args.new_lots[0] >= FINAL_NEW_LOTS_FROM:
                if not args.final_test:
                    raise SystemExit("these lots are for finished cars, give a --final-test REASON")
                use = f"parking {way}, {args.new_lots[1]} new lots, {args.run.name}"
                record_test_use(use, args.final_test)
            car = Setting(args.errors, True, args.errors, args.tries, args.refuse)
            report = test_new_lots(chosen, *args.new_lots, way, hidden, pool, car)
            print({k: v for k, v in report.items() if k != "failed"})
            refusing = "-refuse" if args.refuse else ""
            path = args.run / f"lots-{args.new_lots[0]}-{args.new_lots[1]}{name}{refusing}.json"
            path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            return
        if args.final_test:
            record_test_use(f"parking {way}{name}, {args.run.name}", args.final_test)
        pair = np.array([first, chosen])
        runs = drive_all(pair, list(lots), way, FULL, hidden, pool, setting=driving)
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
