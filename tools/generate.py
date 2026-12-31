"""Record training data: the expert drives many tracks, disturbed by noise.

Usage: uv run python -m tools.generate --split train --frames 20000 [--randomize]

Perfect driving would never show how to get back to the centre. So every run starts off
centre and turned, and smooth noise pushes the car around while it drives. The label is
always the clean steering of the expert for the state in which the image was taken.

With --randomize every run has other colours, light, camera mounting and delays (M8).
With --driver a trained network drives instead, without noise, and the expert only labels.
This shows the mistakes that this network really makes (DAgger, M8). Use --skip-tracks then,
so that new tracks are used.
"""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np
import torch

from car.interfaces import Command
from car.policy import Policy, load_network_policy
from ml.dataset import SEED_RANGES, RunRecorder
from ml.evaluate import make_world, nominal_conditions
from sim.expert import Expert
from sim.world import World

NOISE_MEMORY = 0.9  # share of the noise kept from one control step to the next
MAX_START_OFFSET_M = 0.15
MAX_START_TURN_DEG = 20.0
FRAMES_PER_RUN = 100  # 5 s, so many different tracks and starts are seen
DROPPED_S = 0.5  # removed from the end of a run that leaves the road


@dataclass(frozen=True)
class Sample:
    """Everything known at the moment one image was taken."""

    image: np.ndarray
    t: float
    steering_label: float
    steering_applied: float
    speed: float
    center_error: float
    heading_error: float


def drive_run(
    world: World,
    expert: Expert,
    rng: np.random.Generator,
    noise_std: float,
    period_s: float,
    driver: Policy | None = None,
) -> tuple[list[Sample], bool]:
    """Drive from the current state. Return the usable samples and whether the car left the road."""
    samples = []
    noise = 0.0
    for _ in range(FRAMES_PER_RUN):
        clean = expert.command(world.state, world.position)
        noise = NOISE_MEMORY * noise + rng.normal(0.0, noise_std)
        frame = world.read()
        command = clean if driver is None else driver(frame)
        applied = min(max(command.steering + noise, -1.0), 1.0)
        samples.append(
            Sample(
                image=frame.image,
                t=frame.t,
                steering_label=clean.steering,
                steering_applied=applied,
                speed=world.state.speed_mps,
                center_error=world.center_error_m,
                heading_error=world.heading_error_rad,
            )
        )
        world.apply(Command(steering=applied, speed=command.speed))
        world.advance(period_s)
        if world.off_track:
            return samples[: -round(DROPPED_S / period_s)], True
    return samples, False


def record_run(
    numbered_seed: tuple[int, int],
    split: str,
    noise_std: float,
    randomized: bool,
    driver: Path | None,
    recovery: bool,
) -> tuple[str, dict[str, Any], list[Sample]]:
    """Drive one track. Return the name, the description and the samples of the run."""
    torch.set_num_threads(1)
    run_index, seed = numbered_seed
    rng = np.random.default_rng([seed, 1])  # the track itself uses the seed alone
    direction = 1 if run_index % 2 == 0 else -1
    nominal = nominal_conditions()
    world = make_world(seed, direction, randomized)
    start = {
        "progress_m": rng.uniform(0.0, world.track.length_m),
        "left_m": rng.uniform(-MAX_START_OFFSET_M, MAX_START_OFFSET_M),
        "turn_left_rad": np.deg2rad(rng.uniform(-MAX_START_TURN_DEG, MAX_START_TURN_DEG)),
    }
    if not recovery:
        start["left_m"] = start["turn_left_rad"] = 0.0
    world.reset(**start, direction=direction)
    policy = None
    if driver is not None:
        policy = load_network_policy(driver, nominal.camera, nominal.car, torch.device("cpu"))
    expert = Expert(world.track, nominal.car, direction)
    samples, left = drive_run(world, expert, rng, noise_std, world.control_period_s, policy)
    meta = {
        "source": "expert" if driver is None else str(driver),
        "split": split,
        "track_seed": seed,
        "direction": "counter-clockwise" if direction == 1 else "clockwise",
        "noise_std": noise_std,
        "start": {name: float(value) for name, value in start.items()},
        "left_road": left,
        "randomized": randomized,
        "config": {name: asdict(value) for name, value in vars(world.conditions).items()},
    }
    return f"{seed:05d}-{'ccw' if direction == 1 else 'cw'}", meta, samples


def generate(
    split: str,
    frame_count: int,
    output: Path,
    noise_std: float,
    *,
    randomized: bool = False,
    driver: Path | None = None,
    skip_tracks: int = 0,
    recovery: bool = True,
) -> None:
    """Record runs, one per track, until there are exactly `frame_count` frames."""
    if output.exists() and any(output.iterdir()):
        raise SystemExit(f"{output} already contains data. Delete it or choose another --output.")
    job = partial(
        record_run,
        split=split,
        noise_std=noise_std if recovery else 0.0,
        randomized=randomized,
        driver=driver,
        recovery=recovery,
    )
    seeds = list(enumerate(SEED_RANGES[split][skip_tracks:]))
    total = left_road = 0
    workers = os.cpu_count() or 1
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        # In small groups, because all images of a group are in memory at the same time.
        for first in range(0, len(seeds), 2 * workers):
            for name, meta, samples in pool.map(job, seeds[first : first + 2 * workers]):
                samples = samples[: frame_count - total]
                if not samples:
                    continue
                left_road += meta["left_road"]
                with RunRecorder(output / name, meta) as recorder:
                    for sample in samples:
                        values = vars(sample).copy()
                        recorder.add(values.pop("image"), **values)
                total += len(samples)
            print(f"{total}/{frame_count} frames", flush=True)
            if total == frame_count:
                print(f"saved {total} frames to {output}")
                print(f"runs that left the road: {left_road}")
                return
    raise SystemExit(f"only {total} frames after using every {split} track")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    # The final test tracks are left out on purpose: they are only for the driving test.
    parser.add_argument("--split", choices=["train", "val"], required=True)
    parser.add_argument("--frames", type=int, required=True)
    parser.add_argument("--output", type=Path, help="default: data/<split>")
    parser.add_argument("--noise", type=float, default=0.05, help="noise added per control step")
    parser.add_argument("--randomize", action="store_true", help="other conditions in every run")
    parser.add_argument("--driver", type=Path, help="weights of a network that drives (DAgger)")
    parser.add_argument("--skip-tracks", type=int, default=0, help="leave out the first tracks")
    parser.add_argument(
        "--no-recovery",
        action="store_true",
        help="perfect starts and no noise, only to measure how much recovery helps",
    )
    args = parser.parse_args()
    generate(
        args.split,
        args.frames,
        args.output or Path("data") / args.split,
        0.0 if args.driver else args.noise,
        randomized=args.randomize,
        driver=args.driver,
        skip_tracks=args.skip_tracks,
        recovery=not args.no_recovery,
    )


if __name__ == "__main__":
    main()
