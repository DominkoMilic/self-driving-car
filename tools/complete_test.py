"""Test of one complete drive: along the track, around an obstacle, off the road, and park.

Usage: uv run python -m tools.complete_test --tracks 30000 200
       --final-test REASON is needed from track 40,000 on

The car starts on a new track, with random conditions and noisy sensors, and goes around an
obstacle on the way. A blue line leads from the road to a lot of any kind. The car sees it, follows
it, and stops before the bar at its end. There it measures where it stands, and the parking car
takes over, with the same crooked wheels, late commands and noisy sensors.
"""

import argparse
import json
import math
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from car.blue_line import BarPose, BlueLine
from car.config import (
    CONFIG_DIR,
    BlueLineConfig,
    DistanceRingConfig,
    ParkingConfig,
    ParkingErrorsConfig,
    RandomizeConfig,
    TrackConfig,
    load_config,
)
from ml.dataset import git_commit
from ml.evaluate import nominal_conditions, record_test_use
from ml.one_car import OneCar, mixed_lot
from ml.park import ParkingRun
from sim.obstacles import Obstacle, gap_m
from sim.parking import Box, Errors, random_errors
from sim.randomize import randomize
from sim.site import WORLD_M, Site, bar_in_lot_m, paint, place_lot
from sim.track import generate_track
from sim.world import World
from tools.around_test import DRIVER as DRIVER_FILE
from tools.around_test import (
    FINAL_TRACKS_FROM,
    NEW_TRACKS_FROM,
    ROAD,
    ROOM_M,
    Movement,
    NoisyRing,
    corners_out_m,
    make_driver,
    place,
    random_shape,
)

START_BEFORE_M = (6.0, 9.0)  # the car starts so far before the line
OBSTACLE_BEFORE_M = (2.2, 3.5)  # and the obstacle stands so far before it
TIME_LIMIT_S = 90.0
STANDS_S = 1.0  # so long before the bar, then the parking car takes over
GIVES_UP_S = 8.0
CAR_COLOUR = (150, 60, 50)


@dataclass(frozen=True)
class CompleteDrive:
    seed: int
    direction: int
    kind: str
    way: str
    end: str
    time_s: float
    parking_time_s: float
    passed: bool  # the obstacle on the road is behind it
    smallest_gap_m: float
    farthest_out_m: float  # of the body, before the car reached the line
    bar_error_m: float  # how wrong the car was about its place before the bar
    bar_error_rad: float
    reason: str | None


def make_site(seed: int) -> Site:
    conditions = nominal_conditions()
    track = generate_track(seed, conditions.track)
    lot = mixed_lot(seed, load_config(ParkingConfig, CONFIG_DIR / "parking.yaml"))
    site = place_lot(track, 1 if seed % 2 == 0 else -1, lot)
    if site is None:
        raise RuntimeError(f"the lot fits nowhere beside track {seed}")
    return site


def make_site_world(site: Site, seed: int) -> World:
    """The world with the lot. The parked cars are upright cylinders for the sensors here."""
    nominal = nominal_conditions()
    ranges = load_config(RandomizeConfig, CONFIG_DIR / "randomize.yaml")
    c = randomize(nominal, ranges, seed, site.direction)
    ground: TrackConfig = replace(c.track, world_size_m=WORLD_M)
    world = World(
        site.track,
        c.car,
        c.camera,
        ground,
        network_rows_only=True,
        effects=c.effects,
        paint=lambda texture: paint(texture, site, ground),
    )
    rng = np.random.default_rng([seed, 51])
    track, direction, half = site.track, site.direction, site.track.road_width_m / 2
    exit_m = direction * site.exit_m
    shape = random_shape(rng, (0.03, 0.08))
    least = max(ROOM_M - half + shape["radius_m"], 0.0)
    where = exit_m - rng.uniform(*OBSTACLE_BEFORE_M)
    left = rng.uniform(least, half) * rng.choice((1, -1))
    world.obstacles.append(place(track, direction * where, left, **shape))
    shape = random_shape(rng, (0.03, 0.10))
    left = (half + 0.05 + shape["radius_m"]) * rng.choice((1, -1))
    where -= rng.uniform(0.6, 1.5)
    world.obstacles.append(place(track, direction * where, left, **shape))
    for box in site.lot.parked:
        world.obstacles.extend(_cylinders(site.box_in_world(box)))
    world.reset(progress_m=direction * (exit_m - rng.uniform(*START_BEFORE_M)), direction=direction)
    return world


def _cylinders(car: Box) -> list[Obstacle]:
    radius = 0.045
    cos, sin = math.cos(car.heading_rad), math.sin(car.heading_rad)
    x, y = car.half_length_m - radius, car.half_width_m - radius
    return [
        Obstacle(car.x_m + a * cos - b * sin, car.y_m + a * sin + b * cos, radius, 0.10, CAR_COLOUR)
        for a in np.linspace(-x, x, 4)
        for b in (-y, y)
    ]


def believed_place(site: Site, bar: BarPose) -> tuple[float, float, float]:
    """Where the car thinks it is in the lot, from what it saw of the bar."""
    cos, sin = math.cos(bar.turned_rad), math.sin(bar.turned_rad)
    return (
        bar_in_lot_m(site.lot) - (bar.forward_m * cos + bar.left_m * sin),
        bar.forward_m * sin - bar.left_m * cos,
        -bar.turned_rad,
    )


def parking_errors(site: Site, world: World, seed: int, true: tuple, believed: tuple) -> Errors:
    """The errors of this car while parking. Only its speed was not needed until now."""
    config = load_config(ParkingErrorsConfig, CONFIG_DIR / "parking_errors.yaml")
    drawn = random_errors([seed], config)
    nominal = nominal_conditions().car
    car, effects = world.conditions.car, world.conditions.effects
    # The goal seen from where it thinks it is, put where it really is
    turn = true[2] - believed[2]
    dx, dy = site.lot.goal[0] - believed[0], site.lot.goal[1] - believed[1]
    x = true[0] + dx * math.cos(turn) - dy * math.sin(turn)
    y = true[1] + dx * math.sin(turn) + dy * math.cos(turn)
    return replace(
        drawn,
        goal=np.array([[x - site.lot.goal[0], y - site.lot.goal[1], turn]]),
        delay_s=np.array([car.command_delay_s]),
        steer_lag_scale=np.array([car.steer_lag_s / nominal.steer_lag_s]),
        steer_offset_rad=np.array([effects.steering_offset * nominal.max_steer_rad]),
    )


def run(
    seed: int, road: Path = ROAD, log: list | None = None
) -> tuple[CompleteDrive, ParkingRun | None]:
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    site = make_site(seed)
    world = make_site_world(site, seed)
    nominal = nominal_conditions()
    car = make_driver(world, site.direction, road, DRIVER_FILE)
    line = BlueLine(
        load_config(BlueLineConfig, CONFIG_DIR / "blue_line.yaml"), nominal.camera, nominal.car
    )
    car.line = line
    ring = NoisyRing(
        world, load_config(DistanceRingConfig, CONFIG_DIR / "distance_ring.yaml"), seed
    )
    movement = Movement(world, seed)
    period = world.control_period_s
    end, smallest, farthest, still, left_road = "time limit", math.inf, -math.inf, 0.0, False
    obstacle = world.obstacles[0]
    on_road = site.direction * site.track.locate(obstacle.x_m, obstacle.y_m).progress_m
    start = site.direction * world.position.progress_m
    to_obstacle = (on_road - start) % site.track.length_m
    parked_cars = world.obstacles[2:]
    while world.time_s < TIME_LIMIT_S:
        command = car.step(world, ring, world, movement, lambda: world.time_s)
        if log is not None:
            log.append((world.state, command, car, world))
        for _ in range(5):
            world.advance(period / 5)
            s = world.state
            gap = min(gap_m(o, s) for o in world.obstacles[:2])
            # The corners of a parked car are up to 2 cm outside its cylinders
            gap = min(gap, min((gap_m(o, s) for o in parked_cars), default=9.0) - 0.02)
            smallest = min(smallest, gap)
        if not line.active:
            farthest = max(farthest, corners_out_m(world))
        else:
            left_road = True
        still = still + period if abs(world.state.speed_mps) < 0.005 else 0.0
        if smallest <= 0.0:
            end = "hit"
        elif still >= STANDS_S and line.arrived:
            end = "at the bar"
        elif still >= GIVES_UP_S:
            end = "emergency stop" if car.safety.stopped else "stopped"
        elif world.off_track and not left_road:
            end = "off track"
        elif left_road and world.laps.distance_m > to_obstacle + 8.0:
            end = "lost"
        else:
            continue
        break
    s = world.state
    true = site.to_lot(s.x_m, s.y_m, s.heading_rad)
    bar, parking, off, turned = line.bar(), None, 9.0, 9.0
    if end == "at the bar" and bar is None:
        end = "no bar"
    if end == "at the bar":
        believed = believed_place(site, bar)
        off = math.hypot(true[0] - believed[0], true[1] - believed[1])
        turned = true[2] - believed[2]
        errors = parking_errors(site, world, seed, true, believed)
        lot = replace(site.lot, start=true, start_speed_mps=0.0, start_curvature=0.0)
        parking = OneCar.load().park([lot], [seed], errors=[errors])[0]
        end = parking.end
    drive = CompleteDrive(
        seed,
        site.direction,
        site.lot.kind,
        site.lot.way,
        end,
        round(world.time_s, 1),
        0.0 if parking is None else round(float(parking.time_s), 1),
        world.laps.distance_m > to_obstacle + 0.1,
        round(smallest, 4),
        round(farthest, 4),
        round(float(off), 4),
        round(float(turned), 4),
        car.safety.stop_reason,
    )
    return drive, parking


def drive_only(seed: int, road: Path) -> CompleteDrive:
    return run(seed, road)[0]


def summary(runs: list[CompleteDrive]) -> dict[str, Any]:
    asked = [r for r in runs if r.end != "refused"]
    at_bar = [r for r in runs if r.bar_error_m < 9.0]
    parked = sum(r.end == "parked" for r in runs)
    return {
        "drives": len(runs),
        "ends": dict(Counter(r.end for r in runs)),
        "touched": sum(r.end == "hit" for r in runs),
        "refused": len(runs) - len(asked),
        "parked": parked,
        "parked_of_not_refused": round(parked / max(len(asked), 1), 4),
        "reached_the_bar": len(at_bar),
        "body_left_road": sum(r.farthest_out_m > 0 for r in runs),
        "bar_error_mean_m": round(float(np.mean([r.bar_error_m for r in at_bar])), 4),
        "bar_error_95_m": round(float(np.percentile([r.bar_error_m for r in at_bar], 95)), 4),
        "bar_error_most_m": max(r.bar_error_m for r in at_bar),
        "mean_time_s": round(float(np.mean([r.time_s + r.parking_time_s for r in runs])), 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--tracks", type=int, nargs=2, metavar=("FIRST", "COUNT"), required=True)
    parser.add_argument("--road", type=Path, default=ROAD, help="the exported road finder")
    parser.add_argument("--show", type=int, default=12, help="print this many drives that failed")
    parser.add_argument("--final-test", metavar="REASON")
    args = parser.parse_args()
    first, count = args.tracks
    if first < NEW_TRACKS_FROM:
        parser.error(f"new tracks begin at {NEW_TRACKS_FROM}")
    if first + count > FINAL_TRACKS_FROM:
        if not args.final_test:
            parser.error("these tracks are for finished cars, give a --final-test REASON")
        record_test_use(f"complete drive, {count} tracks from {first}", args.final_test)
    began = time.monotonic()
    with ProcessPoolExecutor(os.cpu_count(), mp_context=get_context("spawn")) as pool:
        job = partial(drive_only, road=args.road)
        runs = list(pool.map(job, range(first, first + count), chunksize=2))
    failed = [r for r in runs if r.end not in ("parked", "refused")]
    for r in failed[: args.show]:
        print(r)
    report = {**summary(runs), "first_track": first, "git_commit": git_commit()}
    for name, value in report.items():
        print(f"{name:32} {value}")
    print(f"{time.monotonic() - began:.0f} s")
    path = Path("runs") / f"complete-{first}-{count}.json"
    path.parent.mkdir(exist_ok=True)
    data = {**report, "failed": [asdict(r) for r in failed]}
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
