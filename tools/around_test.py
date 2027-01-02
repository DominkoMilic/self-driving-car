"""Test of going around obstacles, with random conditions and noisy sensors.

Usage: uv run python -m tools.around_test --tracks 30000 200              # laps with obstacles
       uv run python -m tools.around_test --tracks 30000 200 --narrow     # gaps of 20 to 24 cm
       uv run python -m tools.around_test --tracks 30000 200 --no-room    # the car must stop
       uv run python -m tools.around_test --tracks 30000 200 --free       # nothing on the road
       uv run python -m tools.around_test --tracks 30000 200 --only-driver
           # also nothing on the road, and only the driving network drives, for comparison
       add --true-road to give the car the true road instead of the road finder
       --final-test REASON is needed from track 40,000 on

With room: one lap, three obstacles on the road and three beside it. The widest gap beside each
one on the road is at least 24 cm. Narrow: the same with 20 to 24 cm. No room: one obstacle, and
the widest gap is less than 18 cm. The car is 16 cm wide.
"""

import argparse
import json
import math
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from car.config import (
    CONFIG_DIR,
    DistanceRingConfig,
    GoAroundConfig,
    ParkingGuardConfig,
    SafetyConfig,
    load_config,
)
from car.interfaces import Frame
from car.policy import load_network_policy
from car.road import RoadNetwork
from car.road_driver import RoadDriver
from ml.dataset import git_commit
from ml.evaluate import make_world, nominal_conditions, record_test_use
from ml.road_data import road_points
from sim.obstacles import (
    CAR_FRONT_M,
    CAR_HALF_WIDTH_M,
    CAR_REAR_M,
    Obstacle,
    RingSensor,
    gap_m,
)
from sim.track import Track
from sim.world import World

DRIVER = Path("models/driver.onnx")
ROAD = Path("models/road.onnx")
ROOM_M = 0.24
NARROW_M = 0.20
NO_ROOM_M = 0.18
NOISE_M = 0.01  # as in configs/parking_errors.yaml
MOTION_ERROR = 0.05  # the car measures its own movement at most this wrong, as a part of it
START_FREE_M = 1.8  # no obstacle so close to the start
TIME_LIMIT_S = 120.0
STANDS_S = 3.0  # a car that stands this long has stopped
NEW_TRACKS_FROM, FINAL_TRACKS_FROM = 30_000, 40_000
NEAR_M = 1.0  # of an obstacle: a mistake here counts for it


@dataclass(frozen=True)
class Around:
    seed: int
    direction: int
    end: str  # "finished", "stopped", "emergency stop", "hit" or "time limit"
    passed: int  # obstacles on the road that are behind the car
    on_road: int
    smallest_gap_m: float  # to any obstacle, during the whole drive
    farthest_out_m: float  # how far a corner of the body was beyond the edge of the road
    out_near: int  # obstacles where a corner was beyond the edge
    time_s: float
    center_m: float
    reason: str | None


def place(track: Track, progress_m: float, left_m: float, **shape: Any) -> Obstacle:
    x, y, heading = track.pose_at(progress_m)
    return Obstacle(x - left_m * math.sin(heading), y + left_m * math.cos(heading), **shape)


def random_shape(rng: np.random.Generator, radius: tuple[float, float]) -> dict[str, Any]:
    colour = tuple(int(c) for c in rng.integers(0, 256, 3))
    return {
        "radius_m": rng.uniform(*radius),
        "height_m": rng.uniform(0.08, 0.30),
        "colour": colour,
    }


def put_obstacles(track: Track, seed: int, direction: int, mode: str) -> list[Obstacle]:
    """The ones on the road come first, in the order in which the car meets them."""
    rng = np.random.default_rng([seed, 41])
    half = track.road_width_m / 2
    if mode == "no room":
        shape = random_shape(rng, (0.08, 0.20))
        most = max(NO_ROOM_M - half + shape["radius_m"], 0.0)
        where = direction * rng.uniform(3.0, 5.0)
        return [place(track, where, rng.uniform(-most, most), **shape)]
    free = track.length_m - 2 * START_FREE_M
    on_road, beside = [], []
    if mode in ("room", "narrow"):
        for i in range(3):
            if mode == "room":
                shape = random_shape(rng, (0.03, 0.08))
                least = max(ROOM_M - half + shape["radius_m"], 0.0)
                left = rng.uniform(least, half) * rng.choice((1, -1))
            else:
                shape = random_shape(rng, (0.05, 0.12))
                gap = rng.uniform(NARROW_M, ROOM_M)
                left = (gap - half + shape["radius_m"]) * rng.choice((1, -1))
            where = START_FREE_M + (i + rng.uniform(0.0, 0.5)) / 3 * free
            on_road.append(place(track, direction * where, left, **shape))
    for i in range(3):  # between the others
        shape = random_shape(rng, (0.03, 0.10))
        left = (half + 0.05 + shape["radius_m"]) * rng.choice((1, -1))
        where = START_FREE_M + (i + rng.uniform(0.6, 0.9)) / 3 * free
        beside.append(place(track, direction * where, left, **shape))
    return on_road + beside


class NoisyRing:
    def __init__(self, world: World, config: DistanceRingConfig, seed: int) -> None:
        self._ring = RingSensor(config, world.obstacles, lambda: world.state)
        self._rng = np.random.default_rng([seed, 42])
        self._most = config.max_range_m

    def read(self) -> list[float]:
        exact = np.array(self._ring.read())
        noisy = exact + self._rng.normal(0.0, NOISE_M, len(exact))
        return np.where(exact < self._most, np.clip(noisy, 0.0, self._most), exact).tolist()


class Movement:
    """How far the car has driven since the last question, a little wrong."""

    def __init__(self, world: World, seed: int) -> None:
        self._world, self._last = world, world.state
        rng = np.random.default_rng([seed, 43])
        self._scale = 1 + rng.uniform(-MOTION_ERROR, MOTION_ERROR, 2)

    def __call__(self) -> tuple[float, float, float]:
        old, new = self._last, self._world.state
        self._last = new
        dx, dy = new.x_m - old.x_m, new.y_m - old.y_m
        cos, sin = math.cos(old.heading_rad), math.sin(old.heading_rad)
        far, turn = self._scale
        return (
            far * (dx * cos + dy * sin),
            far * (dy * cos - dx * sin),
            turn * (new.heading_rad - old.heading_rad),
        )


def corners_out_m(world: World) -> float:
    """How far the worst corner of the body is beyond the edge of the road, negative inside."""
    s = world.state
    cos, sin = math.cos(s.heading_rad), math.sin(s.heading_rad)
    return (
        max(
            abs(
                world.track.locate(
                    s.x_m + x * cos - y * sin, s.y_m + x * sin + y * cos
                ).center_error_m
            )
            for x in (CAR_FRONT_M, CAR_REAR_M)
            for y in (CAR_HALF_WIDTH_M, -CAR_HALF_WIDTH_M)
        )
        - world.track.road_width_m / 2
    )


def make_driver(world: World, direction: int, road: Path | None, driver: Path) -> RoadDriver:
    nominal = nominal_conditions()
    if road:
        finder = RoadNetwork(road, nominal.camera)
    else:

        def finder(_: Frame) -> np.ndarray:
            s = world.state
            return road_points(world.track, s.x_m, s.y_m, s.heading_rad, direction)

    return RoadDriver(
        load_network_policy(driver, nominal.camera, nominal.car, torch.device("cpu")),
        finder,
        nominal.car,
        load_config(DistanceRingConfig, CONFIG_DIR / "distance_ring.yaml"),
        load_config(GoAroundConfig, CONFIG_DIR / "go_around.yaml"),
        load_config(ParkingGuardConfig, CONFIG_DIR / "road_guard.yaml"),
        load_config(SafetyConfig, CONFIG_DIR / "safety.yaml"),
        world.track.road_width_m,
    )


def run(
    seed: int, mode: str, road: Path | None, driver: Path = DRIVER, log: list | None = None
) -> Around:
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    direction = 1 if seed % 2 == 0 else -1
    world = make_world(seed, direction, True, network_rows_only=True)
    world.reset(direction=direction)
    world.obstacles.extend(put_obstacles(world.track, seed, direction, mode))
    count = {"room": 3, "narrow": 3, "no room": 1}.get(mode, 0)
    on_road = world.obstacles[:count]
    where = [
        direction * world.track.locate(o.x_m, o.y_m).progress_m % world.track.length_m
        for o in on_road
    ]
    car = make_driver(world, direction, road, driver)
    if mode == "only driver":
        car.around.command = lambda points, readings, normal, allowed: normal
    ring = NoisyRing(
        world, load_config(DistanceRingConfig, CONFIG_DIR / "distance_ring.yaml"), seed
    )
    movement = Movement(world, seed)
    period = world.control_period_s
    end, smallest, farthest, still, errors = "time limit", math.inf, -math.inf, 0.0, []
    out: set[int] = set()
    while world.time_s < TIME_LIMIT_S:
        command = car.step(world, ring, world, movement, lambda: world.time_s)
        if log is not None:
            log.append((world.state, command, car, world))
        for _ in range(5):
            world.advance(period / 5)
            gap = min((gap_m(o, world.state) for o in world.obstacles), default=math.inf)
            smallest = min(smallest, gap)
            if gap <= 0.0:
                break
        errors.append(abs(world.center_error_m))
        beyond = corners_out_m(world)
        farthest = max(farthest, beyond)
        if beyond > 0:
            out |= {i for i, w in enumerate(where) if abs(world.laps.distance_m - w) < NEAR_M}
        still = still + period if abs(world.state.speed_mps) < 0.01 else 0.0
        if smallest <= 0.0:
            end = "hit"
        elif still >= STANDS_S:
            end = "emergency stop" if car.safety.stopped else "stopped"
        elif world.laps.laps >= 1:
            end = "finished"
        elif world.off_track:
            end = "off track"
        else:
            continue
        break
    done = world.laps.distance_m if end != "finished" else math.inf
    return Around(
        seed,
        direction,
        end,
        sum(w + 0.1 < done for w in where),
        count,
        round(smallest, 4) if math.isfinite(smallest) else 9.0,
        round(farthest, 4),
        len(out),
        round(world.time_s, 1),
        round(float(np.mean(errors)), 4),
        car.safety.stop_reason,
    )


def summary(runs: list[Around], mode: str) -> dict[str, Any]:
    on_road = sum(r.on_road for r in runs)
    # Passed means: it is behind the car, and the whole body stayed on the road there
    passed = sum(max(r.passed - r.out_near, 0) for r in runs)
    return {
        "mode": mode,
        "drives": len(runs),
        "ends": dict(Counter(r.end for r in runs)),
        "touched": sum(r.end == "hit" for r in runs),
        "obstacles_on_road": on_road,
        "obstacles_passed": passed,
        "obstacles_where_body_left_road": sum(r.out_near for r in runs),
        "smallest_gap_m": min(r.smallest_gap_m for r in runs),
        "mean_time_s": round(float(np.mean([r.time_s for r in runs])), 1),
        "mean_center_error_m": round(float(np.mean([r.center_m for r in runs])), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--tracks", type=int, nargs=2, metavar=("FIRST", "COUNT"), required=True)
    what = parser.add_mutually_exclusive_group()
    what.add_argument("--no-room", action="store_const", dest="mode", const="no room")
    what.add_argument("--narrow", action="store_const", dest="mode", const="narrow")
    what.add_argument("--free", action="store_const", dest="mode", const="free")
    what.add_argument("--only-driver", action="store_const", dest="mode", const="only driver")
    parser.add_argument("--road", type=Path, default=ROAD, help="the exported road finder")
    parser.add_argument("--true-road", action="store_true")
    parser.add_argument("--show", type=int, default=12, help="print this many drives that failed")
    parser.add_argument("--final-test", metavar="REASON")
    parser.set_defaults(mode="room")
    args = parser.parse_args()
    first, count = args.tracks
    if first < NEW_TRACKS_FROM:
        parser.error(f"new tracks begin at {NEW_TRACKS_FROM}")
    if first + count > FINAL_TRACKS_FROM:
        if not args.final_test:
            parser.error("these tracks are for finished cars, give a --final-test REASON")
        record_test_use(f"going around, {args.mode}, {count} tracks from {first}", args.final_test)
    job = partial(run, mode=args.mode, road=None if args.true_road else args.road)
    began = time.monotonic()
    with ProcessPoolExecutor(os.cpu_count(), mp_context=get_context("spawn")) as pool:
        runs = list(pool.map(job, range(first, first + count), chunksize=4))
    good = "stopped" if args.mode == "no room" else "finished"
    failed = [r for r in runs if r.end != good or r.out_near]
    for r in failed[: args.show]:
        print(r)
    report = {**summary(runs, args.mode), "first_track": first, "git_commit": git_commit()}
    for name, value in report.items():
        print(f"{name:32} {value}")
    print(f"{time.monotonic() - began:.0f} s")
    path = Path("runs") / f"around-{args.mode.replace(' ', '-')}-{first}-{count}.json"
    path.parent.mkdir(exist_ok=True)
    data = {**report, "failed": [asdict(r) for r in failed]}
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
