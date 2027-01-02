"""One car that parks all three ways (the last point of M9C).

It carries one small network for every way, looks at the space it was told, chooses the way with
car/parking_way.py and uses that network. So each skill is as reliable as it was on its own.

Usage: uv run python -m ml.one_car build FORWARDS_RUN BACKWARDS_RUN SIDEWAYS_RUN
       uv run python -m ml.one_car test --lots 35000 1000
       uv run python -m ml.one_car test --lots 50000 3000 --final-test "why"

`build` writes models/parking_car.npz, `test` a report in runs/. The test drives in lots with all
kinds of spaces mixed, with the errors of a real car, and counts the lots that the car accepted.
"""

import argparse
import json
import math
import os
from collections import Counter
from collections.abc import Callable
from concurrent.futures import Executor, ProcessPoolExecutor
from dataclasses import astuple, dataclass
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np

from car.config import (
    CONFIG_DIR,
    ParkingConfig,
    ParkingErrorsConfig,
    ParkingGuardConfig,
    SpaceFinderConfig,
    load_config,
)
from car.parking_way import choose_way
from ml.dataset import git_commit
from ml.evaluate import record_test_use
from ml.evaluate_parking import FINAL_NEW_LOTS_FROM, NEW_LOTS_FROM
from ml.evolve_parking import config_of
from ml.park import ParkingRun, Policy, park_all
from sim.parking import WAYS, Errors, Lot, generate_lot, parked_the_other_way, random_errors

CAR_FILE = Path(__file__).resolve().parent.parent / "models" / "parking_car.npz"
TRIES = 3
CHUNK = 60  # lots that one process drives at once


@dataclass(frozen=True)
class OneCar:
    hidden: int
    networks: dict[str, np.ndarray]  # the weights for every way
    # Gives the commands instead of these networks, made for every way. See ml/one_network.py
    policy: Callable[[str, int], Policy] | None = None

    @classmethod
    def load(cls, path: Path = CAR_FILE) -> "OneCar":
        data = np.load(path)
        return cls(int(data["hidden"]), {way: data[way] for way in WAYS})

    def park(
        self,
        lots: list[Lot],
        seeds: list[int],
        refuse: bool = True,
        errors: list[Errors] | None = None,
    ) -> list[ParkingRun]:
        """One drive in every lot. The lots must already be seen the way that the car chose.

        `errors`: of every car, each alone in a batch of one. Random without them.
        """
        runs: dict[int, ParkingRun] = {}
        for way in WAYS:
            own = [i for i, lot in enumerate(lots) if lot.way == way]
            if not own:
                continue
            if errors:
                columns = [astuple(errors[i]) for i in own]
                wrong = Errors(*(np.concatenate(c) for c in zip(*columns, strict=True)))
            else:
                wrong = random_errors([seeds[i] for i in own], _config(ParkingErrorsConfig))
            drives = park_all(
                np.repeat(self.networks[way][None], len(own), axis=0),
                [lots[i] for i in own],
                self.hidden,
                errors=wrong,
                guard=_config(ParkingGuardConfig),
                finder=_config(SpaceFinderConfig),
                tries=TRIES,
                refuse=refuse,
                policy=self.policy(way, len(own)) if self.policy else None,
            )
            runs.update(zip(own, drives, strict=True))
        return [runs[i] for i in range(len(lots))]


FILES = {
    ParkingConfig: "parking.yaml",
    ParkingErrorsConfig: "parking_errors.yaml",
    ParkingGuardConfig: "parking_guard.yaml",
    SpaceFinderConfig: "space_finder.yaml",
}


def _config(kind: type) -> Any:
    return load_config(kind, CONFIG_DIR / FILES[kind])


def mixed_lot(seed: int, config: ParkingConfig, wish: str | None = None) -> Lot:
    """A random lot with any kind of space, seen the way in which the car chooses to park there."""
    made_for = WAYS[int(np.random.default_rng([seed, 21]).integers(len(WAYS)))]
    lot = generate_lot(seed, made_for, config)
    angle = lot.wanted.heading_rad * lot.side
    way = choose_way(0.0 if lot.kind == "beside" else angle, wish)
    return lot if way == lot.way else parked_the_other_way(lot)


def _drive(car: OneCar, seeds: list[int]) -> list[tuple[str, str, ParkingRun]]:
    lots = [mixed_lot(seed, _config(ParkingConfig)) for seed in seeds]
    return [(lot.kind, lot.way, r) for lot, r in zip(lots, car.park(lots, seeds), strict=True)]


def test(car: OneCar, first: int, count: int, pool: Executor) -> dict[str, Any]:
    """Lots from seed `first` on, until the car has accepted `count` of them."""
    drives: list[tuple[str, str, ParkingRun]] = []
    while (accepted := sum(run.end != "refused" for *_, run in drives)) < count:
        start = first + len(drives)
        seeds = list(range(start, start + math.ceil(1.05 * (count - accepted))))
        jobs = [pool.submit(_drive, car, seeds[i : i + CHUNK]) for i in range(0, len(seeds), CHUNK)]
        drives += [drive for job in jobs for drive in job.result()]
    counted = np.cumsum([run.end != "refused" for *_, run in drives])
    drives = drives[: int(np.searchsorted(counted, count)) + 1]
    groups: dict[str, Counter[str]] = {}
    for kind, way, run in drives:
        groups.setdefault(f"{kind}, {way}", Counter())[run.end] += 1
    ends = Counter(run.end for *_, run in drives)
    return {
        "first_lot": first,
        "lots": len(drives),
        "accepted": count,
        "git_commit": git_commit(),
        "ends": dict(ends),
        "parked": ends["parked"],
        "touched": ends["hit"],
        "refused": ends["refused"],
        "parked_at_first_try": sum(r.end == "parked" and r.tries == 1 for *_, r in drives),
        "mean_time_s": round(
            float(np.mean([r.time_s for *_, r in drives if r.end != "refused"])), 1
        ),
        "groups": {name: dict(own) for name, own in sorted(groups.items())},
        "failed": [
            {"lot": first + i, "way": way, "end": run.end, "off_goal_m": round(run.off_goal_m, 3)}
            for i, (_, way, run) in enumerate(drives)
            if run.end not in ("parked", "refused")
        ],
    }


def build(run_dirs: list[Path], path: Path = CAR_FILE) -> OneCar:
    networks, hidden = {}, set()
    for run_dir in run_dirs:
        info = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        networks[info["way"]] = np.load(run_dir / "chosen.npz")["weights"].astype(np.float32)
        hidden.add(config_of(info).hidden)
    if set(networks) != set(WAYS) or len(hidden) != 1:
        raise SystemExit("give one run for every way, with networks of the same size")
    car = OneCar(hidden.pop(), networks)
    path.parent.mkdir(exist_ok=True)
    np.savez_compressed(
        path, hidden=car.hidden, runs=np.array([d.name for d in run_dirs]), **networks
    )
    return car


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    builder = commands.add_parser("build")
    builder.add_argument("runs", type=Path, nargs=3)
    tester = commands.add_parser("test")
    tester.add_argument("--lots", type=int, nargs=2, metavar=("FIRST", "COUNT"), required=True)
    tester.add_argument("--final-test", metavar="REASON", help="needed from seed 40,000 on")
    args = parser.parse_args()
    if args.command == "build":
        car = build(args.runs)
        print(f"saved {CAR_FILE}, {sum(w.size for w in car.networks.values())} weights")
        return
    first, count = args.lots
    if first < NEW_LOTS_FROM:
        raise SystemExit(f"new lots begin at seed {NEW_LOTS_FROM}")
    if first >= FINAL_NEW_LOTS_FROM:
        if not args.final_test:
            raise SystemExit("these lots are for finished cars, give a --final-test REASON")
        record_test_use(f"one car, {count} mixed lots from {first}", args.final_test)
    with ProcessPoolExecutor(os.cpu_count(), mp_context=get_context("spawn")) as pool:
        report = test(OneCar.load(), first, count, pool)
    print({k: v for k, v in report.items() if k not in ("failed", "groups")})
    for name, ends in report["groups"].items():
        print(f"  {name}: {ends}")
    path = Path("runs") / f"one-car-lots-{first}-{count}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
