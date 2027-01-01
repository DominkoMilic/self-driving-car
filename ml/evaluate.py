"""Driving test: let a policy drive complete tracks and measure how well it does.

Usage: uv run python -m ml.evaluate runs/train-<time>/best.pt
       uv run python -m ml.evaluate expert            (the automatic driver, to compare)
       add --randomize for other colours, light, camera mounting and delays in every run
       add --safety to drive with the safety layer. There are no obstacles, so it must not stop

Every track is driven in both directions from standstill on the centre line. A run ends when
the laps are done, when the car leaves the road, or after a time limit. A track counts as
finished only if both runs are. Writes results.json, drives.json (the paths) and a video.
"""

import argparse
import json
import os
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import cv2
import numpy as np
import onnx
import torch

from car.config import (
    CONFIG_DIR,
    CameraConfig,
    CarConfig,
    DistanceRingConfig,
    DistanceSensorConfig,
    RandomizeConfig,
    SafetyConfig,
    TrackConfig,
    load_config,
)
from car.drive import control_step, safe_control_step
from car.interfaces import Command, DistanceSensor, Frame
from car.policy import Policy, load_network_policy
from car.safety import SafetyLayer
from car.surround import PathSensor
from ml.dataset import SEED_RANGES, git_commit
from sim.expert import Expert
from sim.obstacles import RaySensor, RingSensor
from sim.randomize import Conditions, randomize
from sim.texture import world_to_texture
from sim.track import generate_track
from sim.world import World

EXPERT = "expert"
LAPS = 2
TIME_LIMIT_S = 150.0
# Inside the validation range, but none of the tracks that were used to choose the best epoch.
VALIDATION_SEEDS = range(10_100, 10_120)
MAX_VALIDATION_TRACKS = 100  # the next ones are shown on the replay page
TEST_USES = Path(__file__).resolve().parent.parent / "docs" / "FINAL_TEST_USES.md"

VIEW_HEIGHT = 480
CAMERA_VIEW_WIDTH = 640
STATUS_HEIGHT = 80
WHITE, GREY, RED, YELLOW = (235, 235, 235), (110, 110, 110), (255, 70, 60), (255, 210, 0)


@dataclass(frozen=True)
class Drive:
    """One run. Lists hold one value per control step."""

    seed: int
    direction: int  # 1 = counter-clockwise, -1 = clockwise
    end: str  # "finished", "off track", "time limit" or "emergency stop"
    laps: int
    distance_m: float  # net distance along the track
    backward_m: float  # total distance driven the wrong way
    track_length_m: float
    x: list[float]
    y: list[float]
    heading: list[float]
    steering: list[float]
    speed: list[float]
    center_error: list[float]


def make_sensor(world: World, *, front_only: bool = False) -> DistanceSensor:
    """The ring of sensors, or the single front sensor to compare with."""
    if front_only:
        config = load_config(DistanceSensorConfig, CONFIG_DIR / "distance_sensor.yaml")
        return RaySensor(config, world.obstacles, lambda: world.state)
    config = load_config(DistanceRingConfig, CONFIG_DIR / "distance_ring.yaml")
    ring = RingSensor(config, world.obstacles, lambda: world.state)
    return PathSensor(ring, config, nominal_conditions().car)


def make_safety(world: World) -> SafetyLayer:
    config = load_config(SafetyConfig, CONFIG_DIR / "safety.yaml")
    return SafetyLayer(config, world.control_period_s)


def drive(
    world: World,
    policy: Policy,
    seed: int,
    direction: int,
    laps: int = LAPS,
    *,
    use_safety: bool = False,
) -> Drive:
    """Let the policy drive until the laps are done or the run fails."""
    period_s = world.control_period_s
    safety, sensor = make_safety(world), make_sensor(world)
    world.reset(direction=direction)
    log: list[tuple[float, ...]] = []
    end = "time limit"
    while world.time_s < TIME_LIMIT_S:
        state, center_error = world.state, world.center_error_m
        if use_safety:
            command = safe_control_step(world, sensor, world, policy, safety, lambda: world.time_s)
            if command is None:
                print(f"track {seed}: emergency stop, {safety.stop_reason}")
                end = "emergency stop"
                command = Command(steering=0.0, speed=0.0)
        else:
            _, command = control_step(world, world, policy)
        log.append(
            (
                state.x_m,
                state.y_m,
                state.heading_rad,
                command.steering,
                state.speed_mps,
                center_error,
            )
        )
        if end == "emergency stop":
            break
        world.advance(period_s)
        if world.off_track:
            end = "off track"
            break
        if world.laps.laps >= laps:
            end = "finished"
            break
    columns = [[round(float(v), 4) for v in column] for column in zip(*log, strict=True)]
    return Drive(
        seed,
        direction,
        end,
        world.laps.laps,
        round(world.laps.distance_m, 3),
        round(world.laps.backward_m, 3),
        round(world.track.length_m, 3),
        *columns,
    )


def nominal_conditions() -> Conditions:
    return Conditions(
        load_config(CarConfig, CONFIG_DIR / "car.yaml"),
        load_config(CameraConfig, CONFIG_DIR / "camera.yaml"),
        load_config(TrackConfig, CONFIG_DIR / "track.yaml"),
    )


def make_world(
    seed: int, direction: int, randomized: bool, *, network_rows_only: bool = False
) -> World:
    """The world of one run. Place the car with `reset`, which also sets the direction."""
    conditions = nominal_conditions()
    track = generate_track(seed, conditions.track)
    if randomized:
        ranges = load_config(RandomizeConfig, CONFIG_DIR / "randomize.yaml")
        conditions = randomize(conditions, ranges, seed, direction)
    return World(
        track,
        conditions.car,
        conditions.camera,
        conditions.track,
        network_rows_only=network_rows_only,
        effects=conditions.effects if randomized else None,
    )


def drive_track(
    seed: int, policy_name: str, device: str, randomized: bool = False, use_safety: bool = False
) -> list[Drive]:
    """Both directions on one track. Runs in a separate process."""
    torch.set_num_threads(1)
    # Policies only know the normal car and camera, as on a real car.
    car, camera = nominal_conditions().car, nominal_conditions().camera
    drives = []
    for direction in (1, -1):
        world = make_world(seed, direction, randomized, network_rows_only=True)
        track = world.track
        if policy_name == EXPERT:
            policy = expert_policy(world, Expert(track, car, direction))
        else:
            policy = load_network_policy(Path(policy_name), camera, car, torch.device(device))
        drives.append(drive(world, policy, seed, direction, use_safety=use_safety))
    return drives


def expert_policy(world: World, expert: Expert) -> Policy:
    """The expert ignores the image and reads the true position."""
    return lambda frame: expert.command(world.state, world.position)


def drive_all(
    seeds: Sequence[int],
    policy_name: str,
    device: str,
    randomized: bool = False,
    use_safety: bool = False,
) -> list[Drive]:
    """Drive every track, using all processor cores. The result does not depend on their number."""
    job = partial(
        drive_track,
        policy_name=policy_name,
        device=device,
        randomized=randomized,
        use_safety=use_safety,
    )
    workers = min(os.cpu_count() or 1, len(seeds))
    context = get_context("spawn")  # forking is unsafe once PyTorch has started threads
    with ProcessPoolExecutor(workers, mp_context=context) as pool:
        return [d for drives in pool.map(job, seeds) for d in drives]


def run_metrics(d: Drive) -> dict[str, float | int | str]:
    error = np.abs(d.center_error)
    steering_change = np.abs(np.diff(d.steering)) if len(d.steering) > 1 else np.zeros(1)
    return {
        "direction": "counter-clockwise" if d.direction == 1 else "clockwise",
        "end": d.end,
        "laps": d.laps,
        "distance_m": d.distance_m,
        "mean_center_error_m": round(float(error.mean()), 4),
        "max_center_error_m": round(float(error.max()), 4),
        # Average steering change between control steps. Lower is smoother.
        "steering_change": round(float(steering_change.mean()), 4),
        "mean_speed_mps": round(float(np.mean(d.speed)), 3),
    }


def summarise(drives: list[Drive]) -> dict[str, object]:
    """Results per track, and totals over all of them."""
    tracks = []
    for seed in sorted({d.seed for d in drives}):
        runs = [d for d in drives if d.seed == seed]
        tracks.append(
            {
                "seed": seed,
                "length_m": runs[0].track_length_m,
                "finished": all(d.end == "finished" for d in runs),
                "off_track_count": sum(d.end == "off track" for d in runs),
                "runs": [run_metrics(d) for d in runs],
            }
        )
    metrics = [run for track in tracks for run in track["runs"]]
    return {
        "tracks_finished": sum(t["finished"] for t in tracks),
        "tracks": len(tracks),
        "runs_finished": sum(d.end == "finished" for d in drives),
        "runs": len(drives),
        "off_track_count": sum(t["off_track_count"] for t in tracks),
        "mean_center_error_m": round(
            float(np.mean([m["mean_center_error_m"] for m in metrics])), 4
        ),
        "max_center_error_m": max(m["max_center_error_m"] for m in metrics),
        "steering_change": round(float(np.mean([m["steering_change"] for m in metrics])), 4),
        "per_track": tracks,
    }


def network_cost(weights: Path) -> dict[str, float]:
    """Number of weights, and time for one image on one processor core."""
    torch.set_num_threads(1)
    nominal = nominal_conditions()
    policy = load_network_policy(weights, nominal.camera, nominal.car, torch.device("cpu"))
    size = (nominal.camera.image_height_px, nominal.camera.image_width_px, 3)
    frame = Frame(np.zeros(size, dtype=np.uint8), 0.0)
    times = []
    for _ in range(300):
        start = time.perf_counter()
        policy(frame)
        times.append(time.perf_counter() - start)
    if weights.suffix == ".onnx":
        constants = onnx.load(weights).graph.initializer
        count = sum(int(np.prod(w.dims)) for w in constants if w.dims)
    else:
        count = sum(w.numel() for w in torch.load(weights, weights_only=True).values())
    return {"weights": count, "ms_per_image": round(float(np.median(times)) * 1000, 2)}


def choose_for_video(drives: list[Drive], count: int) -> list[Drive]:
    """The first runs in order, plus the worst one, so the video does not hide problems."""

    def badness(d: Drive) -> tuple[bool, float]:
        return d.end != "finished", max(np.abs(d.center_error))

    worst = max(drives, key=badness)
    others = [d for d in drives if d.seed != worst.seed]
    # Alternate directions: track 1 counter-clockwise, track 2 clockwise, and so on.
    first = others[::2][0::2] + others[1::2][1::2]
    first.sort(key=lambda d: d.seed)
    return [*first[: count - 1], worst]


def write_video(drives: list[Drive], path: Path, title: str, randomized: bool = False) -> Path:
    """Replay recorded paths at real speed: camera view, map and status."""
    car, track_config = nominal_conditions().car, nominal_conditions().track
    size = (CAMERA_VIEW_WIDTH + VIEW_HEIGHT, VIEW_HEIGHT + STATUS_HEIGHT)
    writer = None
    for codec in ("avc1", "mp4v"):  # H.264 plays everywhere, but not every system can write it
        writer = cv2.VideoWriter(
            str(path), cv2.VideoWriter_fourcc(*codec), car.control_rate_hz, size
        )
        if writer.isOpened():
            break
    if writer is None or not writer.isOpened():
        raise OSError(f"cannot write video {path}")

    for d in drives:
        world = make_world(d.seed, d.direction, randomized)
        texture = world.texture
        small = cv2.resize(texture, (VIEW_HEIGHT, VIEW_HEIGHT), interpolation=cv2.INTER_AREA)
        scale = VIEW_HEIGHT / len(texture)
        trail = world_to_texture(np.column_stack((d.x, d.y)), track_config) * scale
        trail = np.round(trail * 16).astype(np.int32)  # 1/16 pixel precision
        way = "counter-clockwise" if d.direction == 1 else "clockwise"
        for i in range(len(d.x)):
            view = world.view(d.x[i], d.y[i], d.heading[i])
            view = cv2.resize(view, (CAMERA_VIEW_WIDTH, VIEW_HEIGHT))
            draw_steering_bar(view, d.steering[i])
            overview = small.copy()
            cv2.polylines(overview, [trail[: i + 1]], False, YELLOW, 2, cv2.LINE_AA, 4)
            cv2.circle(overview, trail[i].tolist(), 7 * 16, RED, -1, cv2.LINE_AA, 4)
            status = np.full((STATUS_HEIGHT, size[0], 3), 25, dtype=np.uint8)
            text = (
                f"Track {d.seed}, {way}   {i / car.control_rate_hz:5.1f} s   "
                f"{d.speed[i]:.2f} m/s   {abs(d.center_error[i]):.2f} m from centre"
            )
            put_text(status, title, (12, 30), GREY)
            put_text(status, text, (12, 62), WHITE)
            if i == len(d.x) - 1:
                colour = WHITE if d.end == "finished" else RED
                put_text(status, f"{d.end}, {d.laps} laps", (840, 62), colour)
            picture = np.vstack((np.hstack((view, overview)), status))
            repeats = int(car.control_rate_hz * 1.5) if i == len(d.x) - 1 else 1
            for _ in range(repeats):  # hold the last picture for a moment
                writer.write(picture[..., ::-1])
    writer.release()
    return path


def draw_steering_bar(view: np.ndarray, steering: float) -> None:
    """A bar at the bottom that grows to the side the car steers to."""
    middle, y, half_width = view.shape[1] // 2, view.shape[0] - 24, 150
    cv2.rectangle(view, (middle - half_width, y), (middle + half_width, y + 12), GREY, 1)
    end = middle - round(steering * half_width)  # positive steering is left
    cv2.rectangle(view, (middle, y), (end, y + 12), YELLOW, -1)


def put_text(image: np.ndarray, text: str, at: tuple[int, int], colour: tuple[int, ...]) -> None:
    cv2.putText(image, text, at, cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 1, cv2.LINE_AA)


def print_table(summary: dict) -> None:
    print(f"{'track':>7} {'direction':18}{'end':12}{'laps':>5}{'mean err':>10}{'max err':>9}")
    for track in summary["per_track"]:
        for run in track["runs"]:
            print(
                f"{track['seed']:>7} {run['direction']:18}{run['end']:12}{run['laps']:>5}"
                f"{run['mean_center_error_m']:>8.3f} m{run['max_center_error_m']:>7.3f} m"
            )
    print(f"\ntracks finished   {summary['tracks_finished']} of {summary['tracks']}")
    print(f"runs finished     {summary['runs_finished']} of {summary['runs']}")
    print(f"centre error      mean {summary['mean_center_error_m']:.4f} m, ", end="")
    print(f"max {summary['max_center_error_m']:.4f} m")
    if "weights" in summary:
        print(f"network           {summary['weights']:,} weights, ", end="")
        print(f"{summary['ms_per_image']:.2f} ms per image")
    print(f"steering change   {summary['steering_change']:.4f} per step")


def record_test_use(policy_name: str, reason: str) -> None:
    """The final test tracks lose their value when used often, so every use is written down."""
    if not TEST_USES.exists():
        TEST_USES.write_text("# Uses of the final test tracks\n\n", encoding="utf-8")
    with TEST_USES.open("a", encoding="utf-8") as file:
        file.write(
            f"- {time.strftime('%Y-%m-%d %H:%M')}, `{policy_name}`, {git_commit()}: {reason}\n"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("policy", help=f"a weights file, or '{EXPERT}'")
    parser.add_argument("--output", type=Path, help="default: a new folder in runs/")
    parser.add_argument("--device", default="cpu", help="cpu is fastest for single images")
    parser.add_argument("--video-runs", type=int, default=3, help="0 = no video")
    parser.add_argument("--randomize", action="store_true", help="other conditions in every run")
    parser.add_argument("--safety", action="store_true", help="drive with the safety layer")
    parser.add_argument(
        "--tracks", type=int, default=len(VALIDATION_SEEDS), help="validation tracks"
    )
    parser.add_argument("--final-test", metavar="REASON", help="use the final test tracks")
    args = parser.parse_args()

    if args.policy != EXPERT and not Path(args.policy).is_file():
        parser.error(f"{args.policy} does not exist")
    if not 0 < args.tracks <= MAX_VALIDATION_TRACKS:
        parser.error(f"--tracks must be from 1 to {MAX_VALIDATION_TRACKS}")
    output = args.output or Path("runs") / time.strftime("eval-%Y%m%d-%H%M%S")
    output.mkdir(parents=True)
    seeds = range(VALIDATION_SEEDS.start, VALIDATION_SEEDS.start + args.tracks)
    if args.final_test:
        seeds = SEED_RANGES["test"]
        record_test_use(args.policy, args.final_test)

    start = time.perf_counter()
    drives = drive_all(seeds, args.policy, args.device, args.randomize, args.safety)
    summary = {
        "policy": args.policy,
        "tracks_used": "final test" if args.final_test else "validation",
        "randomized": args.randomize,
        "safety_layer": args.safety,
        "laps_required": LAPS,
        "git_commit": git_commit(),
        **({} if args.policy == EXPERT else network_cost(Path(args.policy))),
        **summarise(drives),
    }
    (output / "results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    text = json.dumps([asdict(d) for d in drives])
    (output / "drives.json").write_text(text + "\n", encoding="utf-8")
    print_table(summary)
    print(f"saved {output} ({time.perf_counter() - start:.0f} s)")
    if args.video_runs > 0:
        name = "Automatic driver" if args.policy == EXPERT else "Neural network, camera only"
        chosen = choose_for_video(drives, args.video_runs)
        print(f"saved {write_video(chosen, output / 'video.mp4', name, args.randomize)}")


if __name__ == "__main__":
    main()
