"""Images and the true place of the road, to train the road finder (car/road.py).

Usage: uv run python -m ml.road_data          # writes data/road/train.npz and val.npz

Nobody drives here. The car is put at random places on and beside the middle of the road, turned to
the left or right, in worlds with random conditions. In most images there are obstacles.
"""

import argparse
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import cv2
import numpy as np

from car.preprocess import preprocess
from car.road import POINTS, SPACING_M
from ml.evaluate import make_world, nominal_conditions
from sim.obstacles import Obstacle
from sim.track import Track

DATA = Path("data/road")
IMAGES_PER_WORLD = 24
WORLDS = {"train": range(0, 5000), "val": range(10_000, 10_100)}
ASIDE_M = 0.22
TURNED_RAD = math.radians(40.0)
WITH_OBSTACLES = 0.7  # part of the images
ON_THE_ROAD = 0.5  # part of the obstacles that surely stand on it
NEAREST_M = 0.25  # in front of the rear axle: nearly at the bumper


def road_points(track: Track, x: float, y: float, heading: float, direction: int) -> np.ndarray:
    """The true middle of the road ahead: metres forward and left of the rear axle."""
    start = track.locate(x, y).progress_m
    places = [track.pose_at(start + direction * i * SPACING_M)[:2] for i in range(POINTS)]
    dx, dy = (np.array(places) - (x, y)).T
    cos, sin = math.cos(heading), math.sin(heading)
    return np.stack([dx * cos + dy * sin, -dx * sin + dy * cos], axis=1)


def random_obstacle(rng: np.random.Generator, track: Track, progress_m: float) -> Obstacle:
    x, y, heading = track.pose_at(progress_m)
    left = rng.uniform(-0.25, 0.25) if rng.random() < ON_THE_ROAD else rng.uniform(-0.45, 0.45)
    return Obstacle(
        x - left * math.sin(heading),
        y + left * math.cos(heading),
        radius_m=rng.uniform(0.03, 0.12),
        height_m=rng.uniform(0.08, 0.30),
        colour=tuple(int(c) for c in rng.integers(0, 256, 3)),
    )


def images_of(seed: int) -> tuple[np.ndarray, np.ndarray]:
    cv2.setNumThreads(1)
    rng = np.random.default_rng([seed, 31])
    direction = 1 if seed % 2 == 0 else -1
    world = make_world(seed, direction, True, network_rows_only=True)
    camera, track = nominal_conditions().camera, world.track
    images, roads = [], []
    for _ in range(IMAGES_PER_WORLD):
        progress = rng.uniform(0.0, track.length_m)
        x, y, heading = track.pose_at(progress)
        left = rng.uniform(-ASIDE_M, ASIDE_M)
        heading += math.pi if direction < 0 else 0.0
        x, y = x - left * math.sin(heading), y + left * math.cos(heading)
        # Mostly about straight ahead, as on a real drive, and sometimes far turned
        heading += float(np.clip(rng.normal(0.0, TURNED_RAD / 2.5), -TURNED_RAD, TURNED_RAD))
        world.obstacles.clear()
        if rng.random() < WITH_OBSTACLES:
            for _ in range(rng.integers(1, 4)):
                ahead = rng.uniform(NEAREST_M, 2.5)
                world.obstacles.append(random_obstacle(rng, track, progress + direction * ahead))
        images.append(preprocess(world.view(x, y, heading), camera))
        roads.append(road_points(track, x, y, heading, direction))
    return np.array(images), np.array(roads, dtype=np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--output", type=Path, default=DATA)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(os.cpu_count(), mp_context=get_context("spawn")) as pool:
        for split, seeds in WORLDS.items():
            began = time.monotonic()
            images, roads = zip(*pool.map(images_of, seeds, chunksize=10), strict=True)
            np.savez(
                args.output / f"{split}.npz",
                images=np.concatenate(images),
                roads=np.concatenate(roads),
            )
            print(
                f"{split}: {len(seeds) * IMAGES_PER_WORLD} images, "
                f"{time.monotonic() - began:.0f} s",
                flush=True,
            )


if __name__ == "__main__":
    main()
