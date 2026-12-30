"""Save 12 camera views next to their top-down positions, and measure rendering speed.

Usage: uv run python -m tools.camera_sheet
"""

import argparse
import math
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from car.config import CONFIG_DIR, CameraConfig, TrackConfig, load_config
from car.preprocess import preprocess
from sim.camera import FloorCamera
from sim.texture import draw_track
from sim.track import generate_track

# Distance left of the centre line (m) and heading left of the road direction (degrees)
OFFSETS = [(0.0, 0), (0.12, 0), (-0.12, 0), (0.0, 20), (0.0, -20), (0.1, -15)] * 2
TOP_VIEW_RADIUS_M = 1.5


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/camera_sheet.png"))
    args = parser.parse_args()

    camera_config = load_config(CameraConfig, CONFIG_DIR / "camera.yaml")
    track_config = load_config(TrackConfig, CONFIG_DIR / "track.yaml")
    camera = FloorCamera(camera_config, track_config)
    half_world = track_config.world_size_m / 2

    figure, axes = plt.subplots(
        6, 6, figsize=(17, 16), width_ratios=[1, 1.35, 1.35] * 2, layout="constrained"
    )
    for i, (left, turn_deg) in enumerate(OFFSETS):
        track = generate_track(i, track_config)
        texture = draw_track(track, track_config)
        x, y, road_heading = track.pose_at(track.length_m * i / len(OFFSETS))
        x, y = x - left * math.sin(road_heading), y + left * math.cos(road_heading)
        heading = road_heading + math.radians(turn_deg)
        image = camera.render(texture, x, y, heading)

        top, view, network = axes[i // 2, 3 * (i % 2) : 3 * (i % 2) + 3]
        top.imshow(texture, extent=(-half_world, half_world, -half_world, half_world))
        top.plot(x, y, "o", color="red", markersize=5)
        arrow = {"color": "red", "width": 0.03, "head_width": 0.14, "zorder": 3}
        top.arrow(x, y, 0.5 * math.cos(heading), 0.5 * math.sin(heading), **arrow)
        top.set_xlim(x - TOP_VIEW_RADIUS_M, x + TOP_VIEW_RADIUS_M)
        top.set_ylim(y - TOP_VIEW_RADIUS_M, y + TOP_VIEW_RADIUS_M)
        top.set_title(f"{i + 1}. track seed {i}")
        view.imshow(image)
        view.set_title(f"{describe(left, 'm')}, turned {describe(turn_deg, 'deg')}")
        network.imshow(preprocess(image, camera_config))
        network.set_title("network input")
    for axis in axes.flat:
        axis.set_axis_off()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=110)
    print(f"saved {args.output}")
    print(f"rendering: {measure_fps(camera, texture):.0f} frames per second")


def describe(value: float, unit: str) -> str:
    if value == 0:
        return f"0 {unit}"
    return f"{abs(value)} {unit} {'left' if value > 0 else 'right'}"


def measure_fps(camera: FloorCamera, texture: np.ndarray, frames: int = 1000) -> float:
    start = time.perf_counter()
    for i in range(frames):
        camera.render(texture, 2.0, 0.0, i * 2 * math.pi / frames)
    return frames / (time.perf_counter() - start)


if __name__ == "__main__":
    main()
