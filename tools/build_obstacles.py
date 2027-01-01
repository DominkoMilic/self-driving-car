"""Record drives with obstacles and their sensor readings for the replay page (web/).

Usage: uv run python -m tools.build_obstacles runs/m8-small/best.onnx

On every showcase track, obstacles stand beside the road, where the car must drive past, and one
stands on the road, where it must stop. The same network drives with the ring of sensors, with
one front sensor, and without the safety layer. Everything is placed by fixed random seeds, and
whatever happens is recorded.
"""

import argparse
import gzip
import json
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np
import torch

from car.config import CONFIG_DIR, DistanceRingConfig, DistanceSensorConfig, load_config
from car.drive import control_step, safe_control_step
from car.policy import load_network_policy
from car.surround import ring_zones, slice_rad
from ml.evaluate import make_safety, make_sensor, make_world, nominal_conditions
from sim.obstacles import Obstacle, RaySensor, RingSensor, gap_m
from sim.track import Track
from tools.build_replay import HEADING_STEP_RAD, OUTPUT, SHOWCASE, STEERING_STEPS, Steps
from tools.obstacle_test import STANDING_MPS, obstacle_beside

SETUPS = ("ring", "front", "none")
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


def record(job: tuple[str, int, int], weights: str) -> dict[str, Any]:
    """Drive one lap, or until the car stops, hits something or leaves the road."""
    torch.set_num_threads(1)
    setup, seed, direction = job
    world = make_world(seed, direction, False, network_rows_only=True)
    world.obstacles.extend(place_obstacles(world.track, seed, direction))
    world.reset(direction=direction)
    nominal = nominal_conditions()
    policy = load_network_policy(Path(weights), nominal.camera, nominal.car, torch.device("cpu"))
    sensor, safety = make_sensor(world, front_only=setup == "front"), make_safety(world)
    ring_config = load_config(DistanceRingConfig, CONFIG_DIR / "distance_ring.yaml")
    ring = RingSensor(ring_config, world.obstacles, lambda: world.state)

    log: dict[str, list[float]] = {k: [] for k in ("x", "y", "heading", "steering", "error")}
    readings: list[list[float]] = []
    steering, end = 0.0, "time limit"
    while world.time_s < TIME_LIMIT_S and end == "time limit":
        s = world.state
        if setup == "ring":
            readings.append(ring.read())
        elif isinstance(sensor, RaySensor):
            readings.append([sensor.read()])
        if setup == "none":
            _, command = control_step(world, world, policy)
        else:
            command = safe_control_step(world, sensor, world, policy, safety, lambda: world.time_s)
        steering = steering if command is None else command.steering  # held while stopping
        for name, value in zip(
            log, (s.x_m, s.y_m, s.heading_rad, steering, world.center_error_m), strict=True
        ):
            log[name].append(value)
        for _ in range(5):
            world.advance(world.control_period_s / 5)
            if min(gap_m(o, world.state) for o in world.obstacles) <= 0.0:
                end = "hit"
                break
        if end == "hit":
            continue
        if world.off_track:
            end = "off track"
        elif safety.stopped and world.state.speed_mps < STANDING_MPS:
            on_road = gap_m(world.obstacles[0], world.state)
            end = "stopped" if on_road < NEEDLESS_M else "needless stop"
        elif world.laps.laps >= 1:
            end = "finished"
    return {
        "setup": setup,
        "seed": seed,
        "direction": direction,
        "end": end,
        "distance_m": world.laps.distance_m,
        "track_length_m": world.track.length_m,
        "gap_m": max(min(gap_m(o, world.state) for o in world.obstacles), 0.0),
        "reason": safety.stop_reason,
        "obstacles": [[round(o.x_m, 3), round(o.y_m, 3)] for o in world.obstacles],
        "log": log,
        "readings": readings,
    }


def zones_of(setup: str) -> dict[str, Any]:
    """Where the sensors look from: forward, left and direction, and the width of each slice."""
    if setup == "ring":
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
    used = 0
    for run in runs:
        scan = np.round(np.array(run["readings"]).ravel() / READING_M).astype(np.uint8)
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
            }
        )
        used += len(scan)
        scans.append(scan)
        print(run["setup"], run["seed"], run["end"], f"{run['distance_m']:.1f} m", run["reason"])
    config = load_config(DistanceRingConfig, CONFIG_DIR / "distance_ring.yaml")
    data = {
        "run": "/".join(Path(weights).parts[-2:]),
        "headingStep": HEADING_STEP_RAD,
        "steeringSteps": STEERING_STEPS,
        "readingStep": READING_M,
        "maxRange": config.max_range_m,
        "obstacle": {"radius": Obstacle.radius_m, "height": Obstacle.height_m},
        "pathBytes": len(steps.tobytes()),
        "setups": list(setups.values()),
    }
    packed = gzip.compress(steps.tobytes() + np.concatenate(scans).tobytes(), mtime=0)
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
