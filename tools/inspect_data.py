"""Check a dataset by eye: random images with their steering, and histograms.

Usage: uv run python -m tools.inspect_data data/train

The yellow curve on each image is the path the car would take if it kept the labelled
steering. The expert aims at the centre line, so the curve ends on it or within a few
centimetres, except where the steering is at its limit.
"""

import argparse
import math
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from car.camera_geometry import focal_length_px
from car.config import CONFIG_DIR, CameraConfig, CarConfig, load_config
from ml.dataset import SEED_RANGES, LogRow, Run, load_run
from sim.expert import lookahead_m

COLUMNS = 5
CAPTION_HEIGHT = 26
YELLOW, WHITE = (255, 210, 0), (255, 255, 255)
SUBPIXEL_BITS = 4


def project_to_image(points: np.ndarray, camera: CameraConfig) -> np.ndarray:
    """Convert floor points (forward, left, from the rear axle) to image column, row."""
    ahead = points[:, 0] - camera.forward_offset_m
    cos, sin = math.cos(camera.pitch_down_rad), math.sin(camera.pitch_down_rad)
    depth = ahead * cos + camera.height_m * sin
    down = camera.height_m * cos - ahead * sin
    focal = focal_length_px(camera)
    column = (camera.image_width_px - 1) / 2 - focal * points[:, 1] / depth
    row = (camera.image_height_px - 1) / 2 + focal * down / depth
    return np.column_stack((column, row))


def steering_path(steering: float, reach_m: float, car: CarConfig) -> np.ndarray:
    """Floor points of the arc driven with constant steering, up to `reach_m` from the axle."""
    curvature = math.tan(steering * car.max_steer_rad) / car.wheelbase_m
    # The straight-line reach is a chord of the arc; convert it to distance along the arc.
    half_angle = math.asin(min(abs(curvature) * reach_m / 2, 1.0))
    length = reach_m if half_angle < 1e-6 else 2 * half_angle / abs(curvature)
    along = np.linspace(0.0, length, 40)
    if abs(curvature) < 1e-6:
        return np.column_stack((along, np.zeros_like(along)))
    angle = along * curvature
    return np.column_stack((np.sin(angle), 1 - np.cos(angle))) / curvature


def draw_label(image: np.ndarray, row: LogRow, camera: CameraConfig, car: CarConfig) -> np.ndarray:
    """Draw the path of the labelled steering and a caption."""
    path = steering_path(row.steering_label, lookahead_m(row.speed), car)
    visible = path[path[:, 0] > camera.forward_offset_m + 0.05]
    result = np.ascontiguousarray(image)
    if len(visible) > 1:
        scale = 2**SUBPIXEL_BITS
        pixels = np.round(project_to_image(visible, camera) * scale).astype(np.int32)
        cv2.polylines(result, [pixels], False, YELLOW, 3, cv2.LINE_AA, SUBPIXEL_BITS)
        cv2.circle(result, pixels[-1].tolist(), 5 * scale, YELLOW, -1, cv2.LINE_AA, SUBPIXEL_BITS)

    side = "left" if row.steering_label > 0 else "right"
    caption = np.zeros((CAPTION_HEIGHT, image.shape[1], 3), dtype=np.uint8)
    text = f"steer {abs(row.steering_label):.2f} {side}   off centre {row.center_error:+.2f} m"
    cv2.putText(caption, text, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, WHITE, 1, cv2.LINE_AA)
    return np.concatenate((caption, result))


def contact_sheet(
    runs: list[Run], count: int, seed: int, camera: CameraConfig, car: CarConfig
) -> np.ndarray:
    """Return randomly chosen images in a grid."""
    frames = [(run, i) for run in runs for i in range(len(run.rows))]
    count = min(count, len(frames))
    chosen = np.random.default_rng(seed).choice(len(frames), count, replace=False)
    tiles = []
    for index in chosen:
        run, i = frames[index]
        tiles.append(draw_label(run.image(i), run.rows[i], camera, car))
    while len(tiles) % COLUMNS:
        tiles.append(np.zeros_like(tiles[0]))
    tiles = [np.pad(tile, ((3, 3), (3, 3), (0, 0))) for tile in tiles]
    rows = [np.hstack(tiles[i : i + COLUMNS]) for i in range(0, len(tiles), COLUMNS)]
    return np.vstack(rows)


def plot_histograms(rows: list[LogRow], path: Path, title: str) -> None:
    panels = [
        ("Steering label (positive = left)", [r.steering_label for r in rows], (-1, 1)),
        ("Off centre, m (positive = left)", [r.center_error for r in rows], (-0.25, 0.25)),
        ("Heading error, deg (positive = left)", np.rad2deg([r.heading_error for r in rows]), None),
        ("Speed, m/s", [r.speed for r in rows], (0, 1.25)),
    ]
    figure, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for axis, (label, values, limits) in zip(axes.flat, panels, strict=True):
        if limits is None:
            limit = float(np.abs(values).max())
            limits = (-limit, limit)
        axis.hist(values, bins=41, range=limits, color="#2a6fbb", edgecolor="white", linewidth=0.5)
        axis.set_xlabel(label)
        axis.set_ylabel("frames")
        axis.spines[["top", "right"]].set_visible(False)
        if limits[0] < 0:
            axis.axvline(0, color="#444444", linewidth=1, linestyle="--")
    figure.suptitle(title)
    figure.savefig(path, dpi=130)
    plt.close(figure)


def summary(runs: list[Run]) -> str:
    """Numbers that show whether the dataset is complete, balanced and correctly split."""
    rows = [row for run in runs for row in run.rows]
    labels = np.array([row.steering_label for row in rows])
    errors = np.abs([row.center_error for row in rows])
    clockwise = sum(len(r.rows) for r in runs if r.meta.get("direction") == "clockwise")
    seeds = {run.meta["track_seed"] for run in runs}
    splits = [name for name, allowed in SEED_RANGES.items() if any(s in allowed for s in seeds)]
    return "\n".join(
        [
            f"frames              {len(rows)} in {len(runs)} runs on {len(seeds)} tracks",
            f"seeds belong to     {', '.join(splits)}",
            f"clockwise frames    {clockwise / len(rows):.1%}",
            f"steering left/right {np.mean(labels > 0):.1%} / {np.mean(labels < 0):.1%}",
            f"steering mean       {labels.mean():+.4f}, standard deviation {labels.std():.3f}",
            f"steering at limit   {np.mean(np.abs(labels) >= 0.999):.1%}",
            f"off centre          mean {errors.mean():.3f} m, over 0.05 m in "
            f"{np.mean(errors > 0.05):.1%}, over 0.10 m in {np.mean(errors > 0.10):.1%}",
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--images", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0, help="chooses the random images")
    parser.add_argument("--output", type=Path, default=Path("runs/inspect"))
    args = parser.parse_args()

    camera = load_config(CameraConfig, CONFIG_DIR / "camera.yaml")
    car = load_config(CarConfig, CONFIG_DIR / "car.yaml")
    runs = [load_run(path) for path in sorted(args.dataset.iterdir()) if path.is_dir()]
    if not any(run.rows for run in runs):
        raise SystemExit(f"no recorded frames in {args.dataset}")
    print(summary(runs))

    args.output.mkdir(parents=True, exist_ok=True)
    name = args.dataset.name
    sheet = contact_sheet(runs, args.images, args.seed, camera, car)
    sheet_path = args.output / f"{name}_images.png"
    cv2.imwrite(str(sheet_path), sheet[..., ::-1])  # OpenCV writes BGR
    histogram_path = args.output / f"{name}_histograms.png"
    rows = [row for run in runs for row in run.rows]
    plot_histograms(rows, histogram_path, f"{name}: {len(rows):,} frames")
    print(f"saved {sheet_path} and {histogram_path}")


if __name__ == "__main__":
    main()
