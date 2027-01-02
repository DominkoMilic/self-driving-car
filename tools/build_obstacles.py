"""Record drives with obstacles and their sensor readings for the replay page (web/).

Usage: uv run python -m tools.build_obstacles runs/m8-small/best.onnx

On every showcase track, obstacles stand beside the road, where the car must drive past, and one
stands on the road, where it must stop. The same network drives with the ring of sensors, with
one front sensor, and without the safety layer. A slow approach to the obstacle on the road shows
all levels of the parking aid. In another setup the automatic driver drives backwards, with the
ring. In the last one the car goes around three obstacles on the road, which stand in other places
than those of the other setups. Everything is placed by fixed random seeds, and whatever happens is
recorded. The parking aid is recorded in every setup, but never used for driving.
"""

import argparse
import gzip
import json
import math
import os
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np
import torch

from car.config import CONFIG_DIR, DistanceRingConfig, DistanceSensorConfig, load_config
from car.drive import control_step, safe_control_step
from car.interfaces import Command
from car.policy import load_network_policy
from car.surround import free_space_m, ring_zones, slice_rad
from ml.evaluate import (
    expert_policy,
    make_safety,
    make_sensor,
    make_world,
    nominal_conditions,
)
from sim.expert import ReverseDriver
from sim.obstacles import Obstacle, RaySensor, RingSensor, gap_m
from sim.track import Track
from sim.world import World
from tools.around_test import DRIVER, ROAD, Movement, make_driver, put_obstacles
from tools.build_replay import HEADING_STEP_RAD, OUTPUT, SHOWCASE, STEERING_STEPS, Steps
from tools.obstacle_test import STANDING_MPS, obstacle_beside

SETUPS = ("ring", "front", "none", "slow", "back", "around")
RING_SETUPS = ("ring", "slow", "back", "around")
SLOW_START_M = 1.2  # the slow approach starts this far before the obstacle on the road
SLOW_MPS = 0.1
SLOW_STOP_M = 0.04  # and ends at this free space
BESIDE = 5
ON_ROAD = (0.55, 0.9)  # part of the lap where the obstacle on the road stands
NEEDLESS_M = 1.0  # farther than this from the obstacle on the road, a stop was needless
TIME_LIMIT_S = 60.0
READING_M = 0.01  # readings are saved in whole centimetres


def place_obstacles(track: Track, seed: int, direction: int) -> list[Obstacle]:
    """The obstacle on the road comes first."""
    rng = np.random.default_rng([seed, 4])
    on_road = direction * rng.uniform(*ON_ROAD) * track.length_m
    obstacles = [Obstacle(*track.pose_at(on_road)[:2])]
    for part in range(BESIDE):  # spread over the lap, on a random side
        progress = (part + rng.uniform(0.3, 1.0)) / BESIDE * track.length_m
        obstacles.append(obstacle_beside(track, progress, int(rng.choice((1, -1)))))
    return obstacles


class SlowActuator:
    """Limits the speed, and stops for good when something is very close to the car."""

    def __init__(self, world: World, nearest_m: Callable[[], float]) -> None:
        self._world = world
        self._nearest_m = nearest_m
        self.stopped = False

    def apply(self, cmd: Command) -> None:
        self.stopped = self.stopped or self._nearest_m() <= SLOW_STOP_M
        if self.stopped:
            self._world.stop()
        else:
            self._world.apply(replace(cmd, speed=min(cmd.speed, SLOW_MPS)))

    def stop(self) -> None:
        self._world.stop()


def record(job: tuple[str, int, int], weights: str) -> dict[str, Any]:
    """Drive one lap, or until the car stops, hits something or leaves the road."""
    torch.set_num_threads(1)
    setup, seed, direction = job
    world = make_world(seed, direction, False, network_rows_only=True)
    around = setup == "around"
    if around:
        world.obstacles.extend(put_obstacles(world.track, seed, direction, "room"))
    else:
        world.obstacles.extend(place_obstacles(world.track, seed, direction))
    if setup == "slow":
        on_road = world.track.locate(world.obstacles[0].x_m, world.obstacles[0].y_m).progress_m
        world.reset(progress_m=on_road - direction * SLOW_START_M, direction=direction)
    else:
        world.reset(direction=direction)
    nominal = nominal_conditions()
    if setup == "back":
        policy = expert_policy(world, ReverseDriver(world.track, nominal.car, direction))
    else:
        policy = load_network_policy(
            Path(weights), nominal.camera, nominal.car, torch.device("cpu")
        )
    sensor, safety = make_sensor(world, front_only=setup == "front"), make_safety(world)
    ring_config = load_config(DistanceRingConfig, CONFIG_DIR / "distance_ring.yaml")
    ring = RingSensor(ring_config, world.obstacles, lambda: world.state)

    if around:
        driver, movement = make_driver(world, direction, ROAD, DRIVER), Movement(world, seed)
        safety = driver.safety

    spaces: list[list[float]] = []
    slow = SlowActuator(world, lambda: min(spaces[-1]))

    log: dict[str, list[float]] = {k: [] for k in ("x", "y", "heading", "steering", "error")}
    readings: list[list[float]] = []
    steering, end, nearest = 0.0, "time limit", math.inf
    while world.time_s < TIME_LIMIT_S and end == "time limit":
        s = world.state
        seen = ring.read()
        spaces.append([0.0 if m is None else m for m in free_space_m(seen, ring_config)])
        if setup in RING_SETUPS:
            readings.append(seen)
        elif isinstance(sensor, RaySensor):
            readings.append([sensor.read()])
        if setup == "none":
            _, command = control_step(world, world, policy)
        elif setup == "slow":
            _, command = control_step(world, slow, policy)
        elif around:
            command = driver.step(world, ring, world, movement, lambda: world.time_s)
        else:
            command = safe_control_step(world, sensor, world, policy, safety, lambda: world.time_s)
        steering = steering if command is None else command.steering  # held while stopping
        for name, value in zip(
            log, (s.x_m, s.y_m, s.heading_rad, steering, world.center_error_m), strict=True
        ):
            log[name].append(value)
        for _ in range(5):
            world.advance(world.control_period_s / 5)
            gap = min(gap_m(o, world.state) for o in world.obstacles)
            nearest = min(nearest, gap)
            if gap <= 0.0:
                end = "hit"
                break
        if end == "hit":
            continue
        if world.off_track:
            end = "off track"
        elif (safety.stopped or slow.stopped) and abs(world.state.speed_mps) < STANDING_MPS:
            on_road = gap_m(world.obstacles[0], world.state)
            end = "stopped" if on_road < NEEDLESS_M else "needless stop"
        elif world.laps.laps >= 1:
            end = "finished"
    return {
        "setup": setup,
        "seed": seed,
        "direction": direction,
        "end": end,
        "distance_m": world.laps.distance_m * (-1 if setup == "back" else 1),
        "track_length_m": world.track.length_m,
        "gap_m": max(nearest if around else gap, 0.0),
        "reason": safety.stop_reason,
        "obstacles": [
            [round(v, 3) for v in (o.x_m, o.y_m, o.radius_m, o.height_m)] for o in world.obstacles
        ],
        "log": log,
        "readings": readings,
        "spaces": spaces,
    }


def zones_of(setup: str) -> dict[str, Any]:
    """Where the sensors look from: forward, left and direction, and the width of each slice."""
    if setup in RING_SETUPS:
        config = load_config(DistanceRingConfig, CONFIG_DIR / "distance_ring.yaml")
        zones = [[z.forward_m, z.left_m, z.angle_rad] for z in ring_zones(config)]
        return {"zones": np.round(zones, 4).tolist(), "slice": round(slice_rad(config), 4)}
    if setup == "front":
        front = load_config(DistanceSensorConfig, CONFIG_DIR / "distance_sensor.yaml")
        return {"zones": [[front.forward_offset_m, 0, 0]], "slice": round(front.beam_rad, 4)}
    return {"zones": [], "slice": 0}


def build(weights: str, output: Path) -> None:
    jobs = [(setup, seed, direction) for setup in SETUPS for seed, direction in SHOWCASE]
    with ProcessPoolExecutor(os.cpu_count(), mp_context=get_context("spawn")) as pool:
        runs = list(pool.map(partial(record, weights=weights), jobs))

    steps = Steps()
    scans: list[np.ndarray] = []
    setups = {name: {"id": name, **zones_of(name), "drives": []} for name in SETUPS}
    spaces: list[np.ndarray] = []
    used = aid_used = 0
    for run in runs:
        scan = np.round(np.array(run["readings"]).ravel() / READING_M).astype(np.uint8)
        # Rounded down, so that the page never shows more space than there is
        space = np.floor(np.array(run["spaces"]).ravel() / READING_M + 1e-6).astype(np.uint8)
        setups[run["setup"]]["drives"].append(
            {
                "track": run["seed"],
                "direction": run["direction"],
                "end": run["end"],
                "score": round(100 * max(run["distance_m"], 0) / run["track_length_m"], 1),
                "distance": round(run["distance_m"], 3),
                "center": round(float(np.mean(np.abs(run["log"]["error"]))), 4),
                "path": steps.add(run["log"]),
                "gap": round(run["gap_m"], 3),
                "obstacles": run["obstacles"],
                "scan": used,
                "aid": aid_used,
            }
        )
        used += len(scan)
        scans.append(scan)
        aid_used += len(space)
        spaces.append(space)
        print(run["setup"], run["seed"], run["end"], f"{run['distance_m']:.1f} m", run["reason"])
    config = load_config(DistanceRingConfig, CONFIG_DIR / "distance_ring.yaml")
    data = {
        "run": "/".join(Path(weights).parts[-2:]),
        "headingStep": HEADING_STEP_RAD,
        "steeringSteps": STEERING_STEPS,
        "readingStep": READING_M,
        "maxRange": config.max_range_m,
        "pathBytes": len(steps.tobytes()),
        "scanBytes": used,
        "aid": {
            "angles": [round(2 * math.pi * i / config.sensors, 4) for i in range(config.sensors)],
            "limits": list(config.level_limits_m),
            "body": [config.center_forward_m, config.half_length_m, config.half_width_m],
        },
        "setups": list(setups.values()),
    }
    packed = gzip.compress(steps.tobytes() + np.concatenate(scans + spaces).tobytes(), mtime=0)
    output.mkdir(parents=True, exist_ok=True)
    meta = json.dumps(data, separators=(",", ":"))
    (output / "obstacles.json").write_text(meta, encoding="utf-8")
    (output / "obstacles.bin").write_bytes(packed)
    print(f"saved {output}/obstacles.*, {(len(meta) + len(packed)) / 1e3:.0f} kB")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("weights")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    build(args.weights, args.output)


if __name__ == "__main__":
    main()
