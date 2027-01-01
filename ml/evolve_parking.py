"""Evolution of parking: cars with random networks try to park, and the best ones have children.

Usage: uv run python -m ml.evolve_parking --way forwards

All cars of a generation park in the same lots, every generation gets new ones, and the lots become
harder from generation to generation. Each run is saved in runs/park-<way>-<time>/:
    config.json           settings and git commit
    stats.csv             scores of every generation
    best.npz              weights of the best car of every generation, one row each
    population/000.npy    weights of every car of every generation
"""

import argparse
import csv
import json
import math
import os
import time
from collections import Counter
from collections.abc import Mapping
from concurrent.futures import Executor, ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from functools import cache
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from car.config import (
    CONFIG_DIR,
    EvolveParkingConfig,
    ParkingConfig,
    ParkingErrorsConfig,
    ParkingGuardConfig,
    SpaceFinderConfig,
    load_config,
)
from ml.dataset import git_commit
from ml.park import ParkingRun, park_all, weight_count
from ml.park import scores as scores_of
from sim.parking import WAYS, generate_lot, random_errors

TRAINING_LOTS = 10_000  # seeds below this number. The tests use higher ones.
# How difficult the lots are where the car starts at the beginning of the way, and the others, where
# it starts nearer: (whole way, near)
Difficulty = tuple[float, float]
FULL: Difficulty = (1.0, 1.0)
NETWORKS = {"forwards": 2, "backwards": 2, "sideways": 3}  # one for every move, see ml/park.py
HARD_BELOW = 0.85  # a lot is hard if a smaller part of the cars parked
CHUNK = 160  # drives that one process calculates together


@cache
def kind_of(seed: int, way: str) -> str:
    return generate_lot(seed, way, load_config(ParkingConfig, CONFIG_DIR / "parking.yaml")).kind


@dataclass(frozen=True)
class Setting:
    """How a car drives: with the errors of a real car or not, and with what help."""

    errors: bool = False
    guard: bool = False  # car/parking_guard.py
    finder: bool = False  # car/space_finder.py, only useful with errors
    tries: int = 1  # car/second_try.py. Evolution only looks at the first
    refuse: bool = False  # spaces that the car could not measure well. Only in tests


PERFECT = Setting()


def setting_of(info: dict) -> Setting:
    """From the `config.json` of a run. Older runs have other names, or drove without help."""
    if "setting" in info:
        return Setting(**info["setting"])
    return Setting(info.get("errors", False), info.get("guarded", False))


def config_of(info: dict) -> EvolveParkingConfig:
    """From the `config.json` of a run. Older runs had no hard lots."""
    return EvolveParkingConfig(**{"hard_lots": 0, **info["evolve"]})


def lots_for(generation: int, way: str, config: EvolveParkingConfig) -> list[int]:
    """Seeds of the lots, with every kind of space equally often."""
    rng = np.random.default_rng([config.seed, generation, 1])
    kinds = ("beside",) if way == "sideways" else ("right angle", "slanted")
    most = math.ceil(config.lots_per_generation / len(kinds))
    count: Counter[str] = Counter()
    seeds: list[int] = []
    for seed in map(int, rng.permutation(TRAINING_LOTS)):
        if len(seeds) == config.lots_per_generation:
            break
        if count[kind_of(seed, way)] < most:
            count[kind_of(seed, way)] += 1
            seeds.append(seed)
    return seeds


def _drive(
    weights: np.ndarray,
    seeds: list[int],
    whole_ways: list[bool],
    way: str,
    difficulty: Difficulty,
    hidden: int,
    setting: Setting,
) -> list[ParkingRun]:
    config = load_config(ParkingConfig, CONFIG_DIR / "parking.yaml")
    own = [difficulty[0 if whole else 1] for whole in whole_ways]
    lots = [
        generate_lot(seed, way, config, *rest)
        for seed, *rest in zip(seeds, own, whole_ways, strict=True)
    ]
    guard = load_config(ParkingGuardConfig, CONFIG_DIR / "parking_guard.yaml")
    finder = load_config(SpaceFinderConfig, CONFIG_DIR / "space_finder.yaml")
    ranges = load_config(ParkingErrorsConfig, CONFIG_DIR / "parking_errors.yaml")
    return park_all(
        weights,
        lots,
        hidden,
        # The errors grow with the difficulty
        errors=random_errors(seeds, ranges, np.array(own)) if setting.errors else None,
        guard=guard if setting.guard else None,
        finder=finder if setting.finder else None,
        tries=setting.tries,
        refuse=setting.refuse,
    )


class HardLots:
    """Lots in which many cars failed, to drive in them again. Rare problems need more practice."""

    def __init__(self, seeds: np.ndarray | None = None) -> None:
        self.seeds = [] if seeds is None else [int(seed) for seed in seeds]

    def choose(self, generation: int, config: EvolveParkingConfig) -> list[int]:
        rng = np.random.default_rng([config.seed, generation, 2])
        count = min(config.hard_lots, len(self.seeds))
        return [int(seed) for seed in rng.choice(self.seeds, count, replace=False)]

    def learn(self, seeds: list[int], parked_share: np.ndarray) -> None:
        """Where nobody parks there is nothing to learn, and where nearly all do neither."""
        for seed, share in zip(seeds, parked_share, strict=True):
            if seed in self.seeds:
                self.seeds.remove(seed)
            if 0 < share < HARD_BELOW:
                self.seeds.append(seed)


def drive_all(
    population: np.ndarray,
    seeds: list[int],
    way: str,
    difficulty: Difficulty,
    hidden: int,
    pool: Executor,
    whole: list[bool] | None = None,
    setting: Setting = PERFECT,
) -> list[list[ParkingRun]]:
    """Every car parks in every lot. `whole` lots start at the beginning of the way."""
    weights = np.repeat(population, len(seeds), axis=0)
    every = seeds * len(population)
    whole = (whole or [False] * len(seeds)) * len(population)
    jobs = [
        pool.submit(
            _drive,
            weights[i : i + CHUNK],
            every[i : i + CHUNK],
            whole[i : i + CHUNK],
            way,
            difficulty,
            hidden,
            setting,
        )
        for i in range(0, len(every), CHUNK)
    ]
    runs = [run for job in jobs for run in job.result()]
    return [runs[i : i + len(seeds)] for i in range(0, len(runs), len(seeds))]


def whole_ways(difficulty: Difficulty, config: EvolveParkingConfig) -> list[bool]:
    """In which lots the car starts at the beginning of the way, however easy the lots are.

    None at first: the cars learn to get into the space. Then every second one, to learn the drive
    past the space. Without these lots, cars that park backwards never learned to drive past.
    """
    both = difficulty[1] >= config.near_until
    return [both and i % 2 == 0 for i in range(config.lots_per_generation)]


def harder(
    difficulty: Difficulty, parked: list[bool], whole: list[bool], config: EvolveParkingConfig
) -> Difficulty:
    """Both groups of lots get harder on their own, when enough cars of the group have parked."""

    def after(now: float, group: list[bool]) -> float:
        if not group or sum(group) < config.harder_when_parked * len(group):
            return now
        return min(round(now + config.difficulty_step, 6), 1.0)

    groups = [
        [p for p, w in zip(parked, whole, strict=True) if w is kind] for kind in (True, False)
    ]
    return after(difficulty[0], groups[0]), after(difficulty[1], groups[1])


class Evolution:
    """Breeds the generations. This is the method sep-CMA-ES (Ros and Hansen, 2008).

    The children are spread at random around one middle. It is the average of the better half of
    their parents, where better ones count more. The spread of every weight adapts: it grows in
    directions where the good cars differ from the old middle, and shrinks elsewhere. So it needs no
    hand-tuned size of the random changes, unlike ml/evolve.py.
    """

    def __init__(self, config: EvolveParkingConfig, networks: int = 2) -> None:
        self._config = config
        n = weight_count(config.hidden, networks)
        children = config.population - 1
        better = children // 2
        shares = math.log(better + 0.5) - np.log(np.arange(1, better + 1))
        self._shares = shares / shares.sum()
        mass = 1 / float(np.sum(self._shares**2))
        # The constants of Hansen's tutorial, faster by (n + 2) / 3 because only the spread of
        # single weights is learned, not how they belong together
        self._step_rate = (mass + 2) / (n + mass + 5)
        self._damping = 1 + 2 * max(0, math.sqrt((mass - 1) / (n + 1)) - 1) + self._step_rate
        self._path_rate = (4 + mass / n) / (n + 4 + 2 * mass / n)
        faster = (n + 2) / 3
        self._one_rate = min(1.0, faster * 2 / ((n + 1.3) ** 2 + mass))
        self._many_rate = min(
            1 - self._one_rate, faster * 2 * (mass - 2 + 1 / mass) / ((n + 2) ** 2 + mass)
        )
        self._mass = mass
        self._normal_length = math.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n**2))
        self.middle = np.zeros(n)
        self._step = config.initial_std
        self._variance = np.ones(n)
        self._step_path = np.zeros(n)
        self._path = np.zeros(n)

    def population(self, generation: int) -> np.ndarray:
        """Car 0 has the weights of the middle itself. The others are spread around it."""
        rng = np.random.default_rng([self._config.seed, generation])
        spread = rng.normal(size=(self._config.population - 1, len(self.middle)))
        children = self.middle + self._step * np.sqrt(self._variance) * spread
        return np.vstack([self.middle, children]).astype(np.float32)

    def learn(self, population: np.ndarray, scores: np.ndarray, generation: int) -> None:
        """Move the middle towards the best cars, and adapt the spread."""
        ranking = 1 + np.argsort(-scores[1:], kind="stable")[: len(self._shares)]
        moves = (population[ranking].astype(float) - self.middle) / self._step
        move = self._shares @ moves
        self.middle = self.middle + self._step * move

        c = self._step_rate
        self._step_path = (1 - c) * self._step_path + math.sqrt(c * (2 - c) * self._mass) * (
            move / np.sqrt(self._variance)
        )
        length = float(np.linalg.norm(self._step_path))
        warm_up = math.sqrt(1 - (1 - c) ** (2 * (generation + 1)))
        steady = length / warm_up < (1.4 + 2 / (len(move) + 1)) * self._normal_length
        p = self._path_rate
        self._path = (1 - p) * self._path + steady * math.sqrt(p * (2 - p) * self._mass) * move
        self._variance = (
            (1 - self._one_rate - self._many_rate) * self._variance
            + self._one_rate * self._path**2
            + self._many_rate * (self._shares @ moves**2)
        )
        self._step *= math.exp(c / self._damping * (length / self._normal_length - 1))
        if self._config.max_std:
            spread = self._step * math.sqrt(float(self._variance.mean()))
            self._step *= min(1.0, self._config.max_std / spread)

    def state(self) -> dict[str, np.ndarray | float]:
        """Everything that changes from generation to generation."""
        names = ("middle", "_step", "_variance", "_step_path", "_path")
        return {name.lstrip("_"): getattr(self, name) for name in names}

    def set_state(self, state: Mapping[str, np.ndarray]) -> None:
        self.middle = state["middle"]
        self._step = float(state["step"])
        self._variance = state["variance"]
        self._step_path = state["step_path"]
        self._path = state["path"]


def evolve(
    config: EvolveParkingConfig,
    way: str,
    run_dir: Path,
    workers: int | None = None,
    setting: Setting = PERFECT,
    start_from: Path | None = None,
    start_difficulty: float = 0.0,
) -> list[dict[str, float]]:
    """Continues where it stopped if `run_dir` already has generations.

    `start_from`: another run. Generation 0 is then spread around the middle of its last one.
    Or a file with the `weights` of one car, and then it is spread around this car.
    """
    (run_dir / "population").mkdir(parents=True, exist_ok=True)
    limit = load_config(ParkingConfig, CONFIG_DIR / "parking.yaml").time_limit_s
    info = {
        "way": way,
        "setting": asdict(setting),
        "start_from": str(start_from) if start_from else None,
        "evolve": asdict(config),
        "weights": weight_count(config.hidden, NETWORKS[way]),
        "git_commit": git_commit(),
    }
    (run_dir / "config.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    evolution = Evolution(config, NETWORKS[way])
    difficulty: Difficulty = (start_difficulty, start_difficulty)
    if start_from:
        if start_from.suffix == ".npz":
            middle = np.load(start_from)["weights"].astype(float)
        else:
            last = sorted((start_from / "population").glob("*.npy"))[-1]
            middle = np.load(last)[0].astype(float)  # car 0 is the middle
        # Cars from before every move had its own network begin with copies of their only one
        evolution.middle = np.resize(middle, evolution.middle.shape)
    hard = HardLots()
    stats: list[dict[str, float]] = []
    best: list[np.ndarray] = []
    if (run_dir / "state.npz").exists():
        with (run_dir / "stats.csv").open(newline="", encoding="utf-8") as file:
            stats = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(file)]
        best = list(np.load(run_dir / "best.npz")["weights"])
        with np.load(run_dir / "state.npz") as state:
            evolution.set_state(state)
            difficulty = tuple(map(float, state["difficulty"]))
            hard = HardLots(state["hard_lots"] if "hard_lots" in state else None)
    with ProcessPoolExecutor(workers or os.cpu_count(), mp_context=get_context("spawn")) as pool:
        for generation in range(len(stats), config.generations):
            start = time.perf_counter()
            population = evolution.population(generation)
            seeds = lots_for(generation, way, config)
            again = [seed for seed in hard.choose(generation, config) if seed not in seeds]
            seeds = again + seeds[len(again) :]
            whole = whole_ways(difficulty, config)
            runs = drive_all(
                population, seeds, way, difficulty, config.hidden, pool, whole, setting
            )
            every = scores_of([run for car in runs for run in car], config, limit)
            scores = every.reshape(len(runs), -1).mean(axis=1)
            evolution.learn(population, scores, generation)
            winner = int(np.argmax(scores))
            hard.learn(seeds, np.mean([[r.end == "parked" for r in car] for car in runs], axis=0))
            best.append(population[winner])
            ends = [r.end for car in runs for r in car]
            stats.append(
                {
                    "generation": generation,
                    "difficulty": difficulty[0],
                    "near_difficulty": difficulty[1],
                    "best": float(scores.max()),
                    "mean": float(scores.mean()),
                    "middle": float(scores[0]),
                    "middle_parked": sum(r.end == "parked" for r in runs[0]),
                    "best_parked": sum(r.end == "parked" for r in runs[winner]),
                    "parked_runs": ends.count("parked"),
                    "hit_runs": ends.count("hit"),
                    "runs": len(ends),
                    "seconds": time.perf_counter() - start,
                }
            )
            s = stats[-1]
            difficulty = harder(difficulty, [r.end == "parked" for r in runs[0]], whole, config)
            save(run_dir, stats, np.array(best), population)
            np.savez(
                run_dir / "state.npz",
                difficulty=difficulty,
                hard_lots=np.array(hard.seeds, dtype=int),
                **evolution.state(),
            )
            print(
                f"generation {generation:3d}  "
                f"difficulty {s['difficulty']:.2f} {s['near_difficulty']:.2f}  "
                f"best {s['best']:5.1f}  mean {s['mean']:5.1f}  "
                f"best car parked {s['best_parked']}/{len(seeds)}  "
                f"middle {s['middle']:5.1f} {s['middle_parked']}/{len(seeds)}  "
                f"all {s['parked_runs']}/{len(ends)}  hit {s['hit_runs']}  "
                f"hard {len(hard.seeds)}  {s['seconds']:.0f} s",
                flush=True,
            )
    return stats


def save(
    run_dir: Path,
    stats: list[dict[str, float]],
    best: np.ndarray,
    population: np.ndarray,
) -> None:
    with (run_dir / "stats.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, list(stats[0]))
        writer.writeheader()
        writer.writerows(stats)
    np.savez_compressed(run_dir / "best.npz", weights=best)
    np.save(run_dir / "population" / f"{len(stats) - 1:03d}.npy", population)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--way", choices=WAYS, default="forwards")
    parser.add_argument("--config", type=Path, default=CONFIG_DIR / "evolve_parking.yaml")
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--workers", type=int, help="processes, default: one per core")
    parser.add_argument(
        "--errors", action="store_true", help="with the errors of a real car, parking_errors.yaml"
    )
    parser.add_argument(
        "--start-from", type=Path, metavar="RUN", help="begin with the cars of this finished run"
    )
    parser.add_argument("--start-difficulty", type=float, default=0.0, help="0 to 1")
    parser.add_argument("--resume", type=Path, metavar="RUN", help="continue this run")
    args = parser.parse_args()
    config = load_config(EvolveParkingConfig, args.config)
    if args.resume:
        info = json.loads((args.resume / "config.json").read_text(encoding="utf-8"))
        old = config_of(info)
        same = replace(config, generations=old.generations, near_until=old.near_until)
        if same != old or info["way"] != args.way:
            raise SystemExit("only `generations` and `near_until` may differ from the old run")
        source = info.get("start_from")
        evolve(
            config,
            args.way,
            args.resume,
            args.workers,
            setting_of(info),
            start_from=Path(source) if source else None,
        )
        return
    run_dir = args.runs_dir / time.strftime(
        f"park-{args.way}{'-errors' if args.errors else ''}-%Y%m%d-%H%M%S"
    )
    weights = weight_count(config.hidden, NETWORKS[args.way])
    print(f"{run_dir}: {config.population} cars with {weights} weights each")
    evolve(
        config,
        args.way,
        run_dir,
        args.workers,
        Setting(args.errors, guard=True, finder=args.errors),
        start_from=args.start_from,
        start_difficulty=args.start_difficulty,
    )


if __name__ == "__main__":
    main()
