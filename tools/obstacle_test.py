"""Stop test: put an obstacle on the road and check that the car stops before it.

Usage: uv run python -m tools.obstacle_test runs/m8-small/best.pt --randomize
       add --place anywhere for random places, bends included, instead of straights
       add --place beside to put the obstacle next to the road, where the car must not stop
       add --front-sensor to use one front sensor instead of the ring
       add --backwards to drive backwards towards it, steered by the automatic driver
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

from car.drive import control_step, safe_control_step
from car.policy import load_network_policy
from ml.evaluate import (
    MAX_VALIDATION_TRACKS,
    VALIDATION_SEEDS,
    expert_policy,
    make_safety,
    make_sensor,
    make_world,
    nominal_conditions,
)
from sim.expert import ReverseDriver
from sim.obstacles import Obstacle, gap_m
from sim.track import Track

COUNT = 50
APPROACH_M = 3.0
STRAIGHT_M = 1.0  # the road before the obstacle that should be straight
TIME_LIMIT_S = 20.0
STANDING_MPS = 0.005
BESIDE_ROAD_M = 0.05  # between the road and an obstacle next to it
PASSED_M = 0.5  # this far behind the car, an obstacle has been passed
PLACES = ("straight", "anywhere", "beside")


@dataclass(frozen=True)
class Stop:
    seed: int
    direction: int
    end: str  # "stopped", "passed", "hit", "off track" or "time limit"
    gap_m: float  # free space between the car and the obstacle at the end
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


def obstacle_beside(track: Track, progress_m: float, side: int) -> Obstacle:
    """An obstacle next to the road. `side` is 1 for the inside of the track, -1 for the outside."""
    x, y, heading = track.pose_at(progress_m)
    aside = side * (track.road_width_m / 2 + BESIDE_ROAD_M + Obstacle.radius_m)
    return Obstacle(x - aside * math.sin(heading), y + aside * math.cos(heading))


def run(
    index: int,
    weights: str | None,
    randomized: bool,
    where: str,
    safe: bool,
    front_only: bool,
) -> Stop:
    torch.set_num_threads(1)
    seed, direction = VALIDATION_SEEDS.start + index, 1 if index % 2 == 0 else -1
    world = make_world(seed, direction, randomized, network_rows_only=True)
    nominal = nominal_conditions()
    if weights is None:  # backwards, where the camera does not help
        policy = expert_policy(world, ReverseDriver(world.track, nominal.car, direction))
        way = -direction
    else:
        policy = load_network_policy(
            Path(weights), nominal.camera, nominal.car, torch.device("cpu")
        )
        way = direction

    if where == "straight":
        place = straightest_place(world.track, way)
    else:
        place = np.random.default_rng(seed).uniform(0.0, world.track.length_m)
    if where == "beside":  # on the inside of the track for half of the runs
        obstacle = obstacle_beside(world.track, place, 1 if index % 4 < 2 else -1)
    else:
        obstacle = Obstacle(*world.track.pose_at(place)[:2])
    world.obstacles.append(obstacle)
    world.reset(progress_m=place - way * APPROACH_M, direction=direction)

    sensor, safety = make_sensor(world, front_only=front_only), make_safety(world)
    period_s = world.control_period_s

    end, top_speed = "time limit", 0.0
    while world.time_s < TIME_LIMIT_S and end == "time limit":
        if safe:
            safe_control_step(world, sensor, world, policy, safety, lambda: world.time_s)
        else:
            control_step(world, world, policy)
        # Look for contact often, because the car moves up to 6 cm per control step.
        for _ in range(5):
            world.advance(period_s / 5)
            top_speed = max(top_speed, abs(world.state.speed_mps))
            if gap_m(obstacle, world.state) <= 0.0:
                end = "hit"
                break
        if end != "hit" and world.off_track:
            end = "off track"
        elif end != "hit" and abs(world.laps.distance_m) > APPROACH_M + PASSED_M:
            end = "passed"
        elif safety.stopped and abs(world.state.speed_mps) < STANDING_MPS and end != "hit":
            end = "stopped"
    return Stop(
        seed,
        direction,
        end,
        round(gap_m(obstacle, world.state), 3),
        round(top_speed, 2),
        round(math.degrees(bend_rad(world.track, place, way)), 1),
        safety.stop_reason,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("weights", nargs="?")
    parser.add_argument("--backwards", action="store_true", help="drive backwards, no network")
    parser.add_argument("--randomize", action="store_true", help="other conditions in every run")
    parser.add_argument("--place", choices=PLACES, default="straight", help="where obstacles are")
    parser.add_argument("--front-sensor", action="store_true", help="one sensor, not the ring")
    parser.add_argument("--no-safety", action="store_true", help="drive without the safety layer")
    parser.add_argument("--skip-tracks", type=int, default=0, help="use later validation tracks")
    parser.add_argument("--output", type=Path, help="save the results as JSON")
    args = parser.parse_args()
    if args.backwards == (args.weights is not None):
        parser.error("give either a network or --backwards")
    if not 0 <= args.skip_tracks <= MAX_VALIDATION_TRACKS - COUNT:
        parser.error(f"--skip-tracks must be from 0 to {MAX_VALIDATION_TRACKS - COUNT}")

    job = partial(
        run,
        weights=args.weights,
        randomized=args.randomize,
        where=args.place,
        safe=not args.no_safety,
        front_only=args.front_sensor,
    )
    with ProcessPoolExecutor(os.cpu_count(), mp_context=get_context("spawn")) as pool:
        stops = list(pool.map(job, range(args.skip_tracks, args.skip_tracks + COUNT)))

    wanted = "passed" if args.place == "beside" else "stopped"
    for s in stops:
        if s.end != wanted:
            print(s)
    good = [s for s in stops if s.end == "stopped"]
    print(f"stopped before    {len(good)} of {len(stops)} obstacles")
    print(f"drove past        {sum(s.end == 'passed' for s in stops)} of {len(stops)}")
    if good:
        gaps = [s.gap_m for s in good]
        print(f"space left        {min(gaps):.2f} to {max(gaps):.2f} m")
    print(f"top speed         {min(s.top_speed_mps for s in stops):.2f} m/s or more")
    print(f"bend before       up to {max(s.bend_deg for s in stops):.1f} degrees in the last metre")
    if args.output:
        args.output.write_text(json.dumps([asdict(s) for s in stops], indent=2) + "\n", "utf-8")


if __name__ == "__main__":
    main()
