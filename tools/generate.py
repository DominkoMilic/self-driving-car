"""Record training data: the expert drives many tracks, disturbed by noise.

Usage: uv run python -m tools.generate --split train --frames 20000

Perfect driving would never show how to get back to the centre. So every run starts off
centre and turned, and smooth noise pushes the car around while it drives. The label is
always the clean steering of the expert for the state in which the image was taken.
"""

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from car.config import CONFIG_DIR, CameraConfig, CarConfig, TrackConfig, load_config
from car.interfaces import Command
from ml.dataset import SEED_RANGES, RunRecorder
from sim.expert import Expert
from sim.track import generate_track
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
    world: World, expert: Expert, rng: np.random.Generator, noise_std: float, period_s: float
) -> tuple[list[Sample], bool]:
    """Drive from the current state. Return the usable samples and whether the car left the road."""
    samples = []
    noise = 0.0
    for _ in range(FRAMES_PER_RUN):
        clean = expert.command(world.state, world.position)
        noise = NOISE_MEMORY * noise + rng.normal(0.0, noise_std)
        applied = min(max(clean.steering + noise, -1.0), 1.0)
        frame = world.read()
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
        world.apply(Command(steering=applied, speed=clean.speed))
        world.advance(period_s)
        if world.off_track:
            return samples[: -round(DROPPED_S / period_s)], True
    return samples, False


def generate(split: str, frame_count: int, output: Path, noise_std: float) -> None:
    """Record runs, one per track, until there are exactly `frame_count` frames."""
    if output.exists() and any(output.iterdir()):
        raise SystemExit(f"{output} already contains data. Delete it or choose another --output.")
    car = load_config(CarConfig, CONFIG_DIR / "car.yaml")
    camera = load_config(CameraConfig, CONFIG_DIR / "camera.yaml")
    track_config = load_config(TrackConfig, CONFIG_DIR / "track.yaml")

    total = left_road = 0
    for run_index, seed in enumerate(SEED_RANGES[split]):
        rng = np.random.default_rng([seed, 1])  # the track itself uses the seed alone
        direction = 1 if run_index % 2 == 0 else -1
        track = generate_track(seed, track_config)
        world = World(track, car, camera, track_config)
        start = {
            "progress_m": rng.uniform(0.0, track.length_m),
            "left_m": rng.uniform(-MAX_START_OFFSET_M, MAX_START_OFFSET_M),
            "turn_left_rad": np.deg2rad(rng.uniform(-MAX_START_TURN_DEG, MAX_START_TURN_DEG)),
        }
        world.reset(**start, direction=direction)
        expert = Expert(track, car, direction)
        samples, left = drive_run(world, expert, rng, noise_std, 1 / car.control_rate_hz)
        left_road += left
        samples = samples[: frame_count - total]
        if not samples:
            continue

        meta = {
            "source": "expert",
            "split": split,
            "track_seed": seed,
            "direction": "counter-clockwise" if direction == 1 else "clockwise",
            "noise_std": noise_std,
            "start": {name: float(value) for name, value in start.items()},
            "left_road": left,
            "config": {
                "car": asdict(car),
                "camera": asdict(camera),
                "track": asdict(track_config),
            },
        }
        name = f"{seed:05d}-{'ccw' if direction == 1 else 'cw'}"
        with RunRecorder(output / name, meta) as recorder:
            for sample in samples:
                values = vars(sample).copy()
                recorder.add(values.pop("image"), **values)
        total += len(samples)
        if (run_index + 1) % 20 == 0:
            print(f"{total}/{frame_count} frames", flush=True)
        if total == frame_count:
            print(f"saved {total} frames from {run_index + 1} tracks to {output}")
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
    args = parser.parse_args()
    generate(args.split, args.frames, args.output or Path("data") / args.split, args.noise)


if __name__ == "__main__":
    main()
