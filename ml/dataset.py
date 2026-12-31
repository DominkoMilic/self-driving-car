"""Recorded runs on disk: one folder with meta.json, log.csv and images/000000.jpg.

Units in log.csv are seconds, m/s, metres and radians. Steering is -1 (right) to 1 (left).
"""

import csv
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, fields
from pathlib import Path
from types import TracebackType
from typing import Any, Self

import cv2
import numpy as np

from car.config import CameraConfig
from car.preprocess import preprocess

JPEG_QUALITY = 95

# Track seeds per use. Never mixed: frames of one track are too alike to be split.
SEED_RANGES = {
    "train": range(0, 10_000),
    "val": range(10_000, 11_000),
    "test": range(20_000, 20_020),
}


@dataclass(frozen=True)
class LogRow:
    """One line of log.csv. All values belong to the moment the image was captured."""

    frame: int
    t: float
    steering_label: float  # what the network should learn
    steering_applied: float  # what was sent to the car
    speed: float  # actual speed
    center_error: float  # positive = left of the centre line
    heading_error: float  # positive = turned left of the road direction


@dataclass(frozen=True)
class Run:
    path: Path
    meta: dict[str, Any]
    rows: list[LogRow]

    def image(self, index: int) -> np.ndarray:
        """Load one camera image as RGB."""
        path = image_path(self.path, self.rows[index].frame)
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"cannot read image {path}")
        return image[..., ::-1]  # OpenCV loads BGR


class RunRecorder:
    """Writes one run while it is being driven. Use it in a `with` block or call `close`."""

    def __init__(self, path: Path, meta: dict[str, Any]) -> None:
        (path / "images").mkdir(parents=True)  # fails rather than overwrite a run
        self.path = path
        self.frame_count = 0
        text = json.dumps({**meta, "git_commit": git_commit()}, indent=2)
        (path / "meta.json").write_text(text + "\n", encoding="utf-8")
        self._file = (path / "log.csv").open("w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file)
        self._writer.writerow(f.name for f in fields(LogRow))

    def add(
        self,
        image: np.ndarray,
        *,
        t: float,
        steering_label: float,
        steering_applied: float,
        speed: float,
        center_error: float,
        heading_error: float,
    ) -> None:
        """Save one RGB image and its values."""
        path = image_path(self.path, self.frame_count)
        if not cv2.imwrite(str(path), image[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]):
            raise OSError(f"cannot write image {path}")
        values = (t, steering_label, steering_applied, speed, center_error, heading_error)
        self._writer.writerow([self.frame_count, *(f"{v:.6f}" for v in values)])
        self.frame_count += 1

    def close(self) -> None:
        self._file.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()


def load_run(path: Path) -> Run:
    """Read a recorded run and check that every image exists. Images are loaded on demand."""
    meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
    names = [f.name for f in fields(LogRow)]
    with (path / "log.csv").open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != names:
            raise ValueError(f"{path}/log.csv: expected columns {names}, got {reader.fieldnames}")
        rows = [
            LogRow(frame=int(line["frame"]), **{n: float(line[n]) for n in names[1:]})
            for line in reader
        ]
    for row in rows:
        if not image_path(path, row.frame).is_file():
            raise ValueError(f"{path}: image of frame {row.frame} is missing")
    return Run(path=path, meta=meta, rows=rows)


def load_samples(dataset: Path, split: str, camera: CameraConfig) -> tuple[np.ndarray, np.ndarray]:
    """Load a whole dataset into memory as network inputs and steering labels.

    Returns uint8 images (N x 3 x height x width) and float32 labels. Fails if a track does
    not belong to the split, because mixing tracks would make validation results too good.
    """
    if not dataset.is_dir():
        raise FileNotFoundError(f"{dataset} does not exist. Create it with tools.generate.")
    runs = [load_run(path) for path in sorted(dataset.iterdir()) if path.is_dir()]
    for run in runs:
        if run.meta["track_seed"] not in SEED_RANGES[split]:
            raise ValueError(f"{run.path}: track {run.meta['track_seed']} is not a {split} track")
    frames = [(run, i) for run in runs for i in range(len(run.rows))]
    if not frames:
        raise ValueError(f"{dataset} contains no frames")

    images = np.empty(
        (len(frames), 3, camera.input_height_px, camera.input_width_px), dtype=np.uint8
    )

    def load(index: int) -> None:
        run, i = frames[index]
        images[index] = preprocess(run.image(i), camera).transpose(2, 0, 1)

    with ThreadPoolExecutor() as pool:
        list(pool.map(load, range(len(frames))))  # list() raises any error from a thread
    labels = np.array([run.rows[i].steering_label for run, i in frames], dtype=np.float32)
    return images, labels


def image_path(run_path: Path, frame: int) -> Path:
    return run_path / "images" / f"{frame:06d}.jpg"


def git_commit() -> str:
    """The code version a run was made with, marked when there were uncommitted changes."""
    result = subprocess.run(
        ["git", "describe", "--always", "--dirty", "--abbrev=40", "--exclude=*"],
        cwd=Path(__file__).parent,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip() if result.returncode == 0 else "unknown"
