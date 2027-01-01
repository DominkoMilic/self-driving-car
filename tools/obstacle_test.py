"""Stop test: put an obstacle on the road and check that the car stops before it.

Usage: uv run python -m tools.obstacle_test runs/m8-small/best.pt --randomize
       add --anywhere for random places, bends included, instead of straights
       add --no-safety to see what happens without the safety layer

The policy drives 50 validation tracks, one obstacle each, in alternating directions. The
car starts 3 m before the obstacle, so it arrives at full speed.
"""

import argparse
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from car.config import CONFIG_DIR, DistanceSensorConfig, SafetyConfig, load_config
from car.drive import control_step, safe_control_step
from car.policy import load_network_policy
from car.safety import SafetyLayer
from ml.evaluate import VALIDATION_SEEDS, make_world, nominal_conditions
from sim.obstacles import Obstacle, RaySensor, gap_m
from sim.track import Track

COUNT = 50
APPROACH_M = 3.0
STRAIGHT_M = 1.0  # the road before the obstacle that should be straight
TIME_LIMIT_S = 20.0
STANDING_MPS = 0.005


@dataclass(frozen=True)
class Stop:
    seed: int
    direction: int
    end: str  # "stopped", "hit", "off track" or "time limit"
    gap_m: float  # free space in front of the car at the end
    top_speed_mps: float
    bend_deg: float  # how much the road turns in the last metre before the obstacle
    reason: str | None


def bend_rad(track: Track, progress_m: float, direction: int) -> float:
    """Range of road headings over the last metre before a place on the track."""
    steps = np.linspace(0.0, STRAIGHT_M, 11)
    headings = np.unwrap([track.pose_at(progress_m - direction * s)[2] for s in steps])
    return float(np.ptp(headings))


def straightest_place(track: Track, direction: int) -> float:
    places = np.arange(0.0, track.length_m, 0.1)
    return float(min(places, key=lambda p: bend_rad(track, p, direction)))


def run(index: int, weights: str, randomized: bool, anywhere: bool, safe: bool) -> Stop:
    torch.set_num_threads(1)
    seed, direction = VALIDATION_SEEDS.start + index, 1 if index % 2 == 0 else -1
    world = make_world(seed, direction, randomized, network_rows_only=True)
    nominal = nominal_conditions()
    policy = load_network_policy(Path(weights), nominal.camera, nominal.car, torch.device("cpu"))

    if anywhere:
        place = np.random.default_rng(seed).uniform(0.0, world.track.length_m)
    else:
        place = straightest_place(world.track, direction)
    obstacle = Obstacle(*world.track.pose_at(place)[:2])
    world.obstacles.append(obstacle)
    world.reset(progress_m=place - direction * APPROACH_M, direction=direction)

    sensor_config = load_config(DistanceSensorConfig, CONFIG_DIR / "distance_sensor.yaml")
    sensor = RaySensor(sensor_config, world.obstacles, lambda: world.state)
    period_s = world.control_period_s
    safety = SafetyLayer(load_config(SafetyConfig, CONFIG_DIR / "safety.yaml"), period_s)

    end, top_speed = "time limit", 0.0
    while world.time_s < TIME_LIMIT_S and end == "time limit":
        if safe:
            safe_control_step(world, sensor, world, policy, safety, lambda: world.time_s)
        else:
            control_step(world, world, policy)
        # Look for contact often, because the car moves up to 6 cm per control step.
        for _ in range(5):
            world.advance(period_s / 5)
            top_speed = max(top_speed, world.state.speed_mps)
            if gap_m(obstacle, world.state) <= 0.0:
                end = "hit"
                break
        if end != "hit" and world.off_track:
            end = "off track"
        elif safety.stopped and world.state.speed_mps < STANDING_MPS and end != "hit":
            end = "stopped"
    return Stop(
        seed,
        direction,
        end,
        round(gap_m(obstacle, world.state), 3),
        round(top_speed, 2),
        round(math.degrees(bend_rad(world.track, place, direction)), 1),
        safety.stop_reason,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("weights")
    parser.add_argument("--randomize", action="store_true", help="other conditions in every run")
    parser.add_argument("--anywhere", action="store_true", help="random places, bends included")
    parser.add_argument("--no-safety", action="store_true", help="drive without the safety layer")
    parser.add_argument("--output", type=Path, help="save the results as JSON")
    args = parser.parse_args()

    job = partial(
        run,
        weights=args.weights,
        randomized=args.randomize,
        anywhere=args.anywhere,
        safe=not args.no_safety,
    )
    with ProcessPoolExecutor(os.cpu_count(), mp_context=get_context("spawn")) as pool:
        stops = list(pool.map(job, range(COUNT)))

    for s in stops:
        if s.end != "stopped":
            print(s)
    good = [s for s in stops if s.end == "stopped"]
    print(f"stopped before    {len(good)} of {len(stops)} obstacles")
    if good:
        gaps = [s.gap_m for s in good]
        print(f"space left        {min(gaps):.2f} to {max(gaps):.2f} m")
    print(f"top speed         {min(s.top_speed_mps for s in stops):.2f} m/s or more")
    print(f"bend before       up to {max(s.bend_deg for s in stops):.1f} degrees in the last metre")
    if args.output:
        args.output.write_text(json.dumps([asdict(s) for s in stops], indent=2) + "\n", "utf-8")


if __name__ == "__main__":
    main()
