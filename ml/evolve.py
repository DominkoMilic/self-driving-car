"""Evolution: cars with random networks drive, and the best ones breed the next generation.

Usage: uv run python -m ml.evolve [--resume]

The networks only see the camera image. Every car of a generation drives the same tracks, and
every generation gets new ones. Each run is saved in runs/evolve-<time>/:
    config.json           settings and git commit
    stats.csv             scores of every generation
    best/000.pt           weights of the best car of every generation
    drives/000.json.gz    path, score and parents of every car, and the automatic driver
    last.npz              what --resume needs
"""

import argparse
import csv
import gzip
import json
import os
import time
from concurrent.futures import Executor, ProcessPoolExecutor
from dataclasses import asdict
from functools import cache, partial
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from car.config import (
    CONFIG_DIR,
    CameraConfig,
    CarConfig,
    EvolveConfig,
    TrackConfig,
    load_config,
)
from car.policy import NetworkPolicy
from ml.dataset import SEED_RANGES, git_commit
from ml.evaluate import Drive, drive, expert_policy
from ml.model import TinyNet
from sim.expert import Expert
from sim.track import generate_track
from sim.world import World

LAPS = 1
STATS = ["generation", "best", "mean", "median", "expert", "finished_runs", "runs", "seconds"]


def weight_count() -> int:
    return len(parameters_to_vector(TinyNet().parameters()))


def model_from(weights: np.ndarray) -> TinyNet:
    model = TinyNet()
    vector_to_parameters(torch.from_numpy(weights.astype(np.float32)), model.parameters())
    return model


def score(d: Drive, config: EvolveConfig, road_width_m: float) -> float:
    """Reward for distance, reduced by poor driving, minus punishments. 100 is perfect."""
    percent = 100 * min(max(d.distance_m, 0.0) / d.track_length_m, 1.0)
    center = min(float(np.mean(np.abs(d.center_error))) / (road_width_m / 2), 1.0)
    changes = np.abs(np.diff(d.steering)) if len(d.steering) > 1 else np.zeros(1)
    # The largest possible change is 2. The root makes every improvement count: without it, or
    # with a cap, rough and slightly less rough cars score the same and nothing improves.
    jerk = float(np.sqrt(changes.mean() / 2))
    quality = 1 - config.center_loss * center - config.jerk_loss * jerk
    punishment = config.backward_punishment * d.backward_m / d.track_length_m
    if d.end == "off track":
        punishment += config.off_track_punishment
    return percent * quality - punishment


def first_population(config: EvolveConfig) -> np.ndarray:
    rng = np.random.default_rng([config.seed, 0])
    return rng.normal(0.0, config.initial_std, (config.population, weight_count()))


def next_population(
    population: np.ndarray, scores: np.ndarray, generation: int, config: EvolveConfig
) -> tuple[np.ndarray, list[list[int]]]:
    """Breed generation number `generation`. Also return the parents of every car.

    The best cars continue unchanged. Every other car takes each weight from one of two good
    parents at random, plus a small random change.
    """
    rng = np.random.default_rng([config.seed, generation])
    ranking = np.argsort(-scores, kind="stable")
    children = [population[i].copy() for i in ranking[: config.elites]]
    parents = [[int(i)] for i in ranking[: config.elites]]
    std = config.mutation_std * config.mutation_decay ** (generation - 1)
    while len(children) < config.population:
        a, b = rng.choice(ranking[: config.parents], 2, replace=False)
        from_a = rng.random(population.shape[1]) < 0.5
        child = np.where(from_a, population[a], population[b])
        children.append(child + rng.normal(0.0, std, len(child)))
        parents.append([int(a), int(b)])
    return np.array(children), parents


def tracks_for(generation: int, config: EvolveConfig) -> list[tuple[int, int]]:
    """Track seeds and directions. Only training tracks are used."""
    rng = np.random.default_rng([config.seed, generation, 1])
    seeds = rng.choice(len(SEED_RANGES["train"]), config.tracks_per_generation, replace=False)
    # Alternate the direction, and start with the other one in every second generation.
    return [(int(s), 1 if (i + generation) % 2 == 0 else -1) for i, s in enumerate(seeds)]


@cache
def _configs() -> tuple[CarConfig, CameraConfig, TrackConfig]:
    return (
        load_config(CarConfig, CONFIG_DIR / "car.yaml"),
        load_config(CameraConfig, CONFIG_DIR / "camera.yaml"),
        load_config(TrackConfig, CONFIG_DIR / "track.yaml"),
    )


_worlds: dict[int, World] = {}  # tracks of the current generation, one copy per process


def _world(seed: int, keep: set[int]) -> World:
    for old in _worlds.keys() - keep:
        del _worlds[old]
    if seed not in _worlds:
        car, camera, track_config = _configs()
        track = generate_track(seed, track_config)
        _worlds[seed] = World(track, car, camera, track_config, network_rows_only=True)
    return _worlds[seed]


def drive_car(weights: np.ndarray | None, tracks: list[tuple[int, int]]) -> list[Drive]:
    """Drive one car on every track. Without weights, the automatic driver drives."""
    torch.set_num_threads(1)
    car, camera, _ = _configs()
    drives = []
    for seed, direction in tracks:
        world = _world(seed, {s for s, _ in tracks})
        if weights is None:
            policy = expert_policy(world, Expert(world.track, car, direction))
        else:
            policy = NetworkPolicy(model_from(weights), camera, car, torch.device("cpu"))
        drives.append(drive(world, policy, seed, direction, LAPS))
    return drives


def run_generation(
    population: np.ndarray, generation: int, config: EvolveConfig, pool: Executor
) -> tuple[np.ndarray, list[list[Drive]], list[Drive]]:
    """Let every car drive. Return the scores, their drives and the automatic driver's drives."""
    tracks = tracks_for(generation, config)
    expert_job = pool.submit(drive_car, None, tracks)
    drives = list(pool.map(partial(drive_car, tracks=tracks), population))
    width = _configs()[2].road_width_m
    scores = np.array([np.mean([score(d, config, width) for d in car]) for car in drives])
    return scores, drives, expert_job.result()


def evolve(
    config: EvolveConfig, run_dir: Path, *, resume: bool = False, stop_after: int | None = None
) -> list[dict[str, float]]:
    """Run all generations. `stop_after` ends early after that one, like an interruption."""
    check(config)
    if resume:
        with np.load(run_dir / "last.npz") as last:
            population, scores = last["population"], last["scores"]
            generation = int(last["generation"]) + 1
        saved = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))["evolve"]
        if {**saved, "generations": 0} != {**asdict(config), "generations": 0}:
            raise ValueError(f"{run_dir} was started with a different evolution config")
        stats = read_stats(run_dir / "stats.csv")[:generation]
        population, parents = next_population(population, scores, generation, config)
    else:
        (run_dir / "best").mkdir(parents=True)
        (run_dir / "drives").mkdir()
        info = {"evolve": asdict(config), "git_commit": git_commit(), "weights": weight_count()}
        (run_dir / "config.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        generation, stats = 0, []
        population, parents = first_population(config), [[] for _ in range(config.population)]

    context = get_context("spawn")  # forking is unsafe once PyTorch has started threads
    with ProcessPoolExecutor(os.cpu_count() or 1, mp_context=context) as pool:
        while generation < config.generations:
            start = time.perf_counter()
            scores, drives, expert = run_generation(population, generation, config, pool)
            width = _configs()[2].road_width_m
            finished = sum(d.end == "finished" for car in drives for d in car)
            row = {
                "generation": generation,
                "best": float(scores.max()),
                "mean": float(scores.mean()),
                "median": float(np.median(scores)),
                "expert": float(np.mean([score(d, config, width) for d in expert])),
                "finished_runs": finished,
                "runs": sum(len(car) for car in drives),
                "seconds": time.perf_counter() - start,
            }
            stats.append(row)
            cars = [
                {
                    "car": i,
                    "score": round(float(scores[i]), 3),
                    "parents": parents[i],
                    "drives": [
                        {"score": round(score(d, config, width), 3), **asdict(d)} for d in drives[i]
                    ],
                }
                for i in range(len(drives))
            ]
            content = {
                "generation": generation,
                "cars": cars,
                "expert": [asdict(d) for d in expert],
            }
            save_generation(run_dir, generation, content, population, scores, stats)
            print(
                f"generation {generation:3d}  best {row['best']:6.1f}  mean {row['mean']:6.1f}  "
                f"expert {row['expert']:5.1f}  finished {finished}/{row['runs']}  "
                f"{row['seconds']:.0f} s",
                flush=True,
            )
            if generation == stop_after:
                break
            generation += 1
            population, parents = next_population(population, scores, generation, config)
    return stats


def check(config: EvolveConfig) -> None:
    if not 0 < config.elites <= config.parents <= config.population or config.parents < 2:
        raise ValueError("need elites <= parents <= population, and at least 2 parents")
    if config.center_loss + config.jerk_loss >= 1:
        raise ValueError("center_loss + jerk_loss must be below 1, or crashing early could pay off")


def save_generation(
    run_dir: Path,
    generation: int,
    content: dict[str, Any],
    population: np.ndarray,
    scores: np.ndarray,
    stats: list[dict[str, float]],
) -> None:
    name = f"{generation:03d}"
    with gzip.open(run_dir / "drives" / f"{name}.json.gz", "wt", encoding="utf-8") as file:
        json.dump(content, file)
    best = model_from(population[int(np.argmax(scores))])
    torch.save(best.state_dict(), run_dir / "best" / f"{name}.pt")
    with (run_dir / "stats.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, STATS)
        writer.writeheader()
        writer.writerows(stats)
    # Written last and replaced in one step, so an interrupted generation is simply repeated.
    temporary = run_dir / "last.tmp.npz"
    np.savez(temporary, population=population, scores=scores, generation=generation)
    os.replace(temporary, run_dir / "last.npz")


def read_stats(path: Path) -> list[dict[str, float]]:
    with path.open(newline="", encoding="utf-8") as file:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(file)]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", type=Path, default=CONFIG_DIR / "evolve.yaml")
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument(
        "--resume",
        action="store_true",
        help="continue the latest evolution, also after raising `generations`",
    )
    args = parser.parse_args()
    config = load_config(EvolveConfig, args.config)
    run_dir = args.runs_dir / time.strftime("evolve-%Y%m%d-%H%M%S")
    if args.resume:
        saved = sorted(args.runs_dir.glob("evolve-*/last.npz"), key=lambda p: p.stat().st_mtime)
        if not saved:
            raise SystemExit("there is no evolution to resume")
        run_dir = saved[-1].parent
    print(f"{run_dir}: {config.population} cars with {weight_count()} weights each")
    evolve(config, run_dir, resume=args.resume)


if __name__ == "__main__":
    main()
