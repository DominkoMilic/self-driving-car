"""Record complete drives for the web page (web/, /complete).

Usage: uv run python -m tools.build_complete [TEST_RESULT]

The first tracks from the seeds that are only used for showing. They are not picked by how well the
car drives there. TEST_RESULT is a file that `tools.complete_test` has written.
"""

import argparse
import gzip
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from car.config import CONFIG_DIR, DistanceRingConfig, load_config
from car.surround import free_space_m
from ml.evaluate import nominal_conditions
from ml.park import ParkingRun
from sim.obstacles import RingSensor
from sim.site import BAR_LENGTH_M, LINE_WIDTH_M, Site
from tools.build_history import DATA, REPLAYS
from tools.build_parking import READING_M, lot_data
from tools.build_replay import HEADING_STEP_RAD, STEERING_STEPS, Steps, road_data, track_data
from tools.complete_test import CompleteDrive, make_site, run

SHOWN = range(10_150, 10_158)


class Recorder:
    """Takes the place of the log of a drive, and keeps what the page shows."""

    def __init__(self) -> None:
        self._config = load_config(DistanceRingConfig, CONFIG_DIR / "distance_ring.yaml")
        self._ring: RingSensor | None = None
        self.path: dict[str, list[float]] = {k: [] for k in ("x", "y", "heading", "steering")}
        self.spaces: list[list[float]] = []
        self.obstacles: list[list[float]] = []

    def append(self, step: tuple) -> None:
        state, command, _, world = step
        if self._ring is None:
            self._ring = RingSensor(self._config, world.obstacles, lambda: world.state)
            self.obstacles = [
                [round(v, 3) for v in (o.x_m, o.y_m, o.radius_m, o.height_m)]
                for o in world.obstacles[:2]
            ]
        held = self.path["steering"][-1] if self.path["steering"] else 0.0
        steering = held if command is None else float(command.steering)
        now = (state.x_m, state.y_m, state.heading_rad, steering)
        for name, value in zip(self.path, now, strict=True):
            self.path[name].append(value)
        self.spaces.append(
            [0.0 if m is None else m for m in free_space_m(self._ring.read(), self._config)]
        )

    def park(self, site: Site, parking: ParkingRun) -> None:
        for x, y, heading, steering, space in zip(
            parking.x, parking.y, parking.heading, parking.steering, parking.spaces, strict=True
        ):
            place = (*site.to_world(float(x), float(y), float(heading)), float(steering))
            for name, value in zip(self.path, place, strict=True):
                self.path[name].append(value)
            self.spaces.append(list(space))


def site_data(site: Site, obstacles: list[list[float]]) -> dict[str, Any]:
    """The lot where it lies in the world, with the track and the blue line."""
    start, end = site.line
    heading = site.origin[2]
    middle, half = (start + end) / 2, float(np.linalg.norm(end - start)) / 2
    line = [*middle, heading, half, LINE_WIDTH_M / 2]
    bar = [*end, heading, LINE_WIDTH_M / 2, BAR_LENGTH_M / 2]
    data = lot_data(site.lot)
    for name in ("spaces", "parked"):
        data[name] = [_in_world(site, box) for box in data[name]]
    return {
        **data,
        "wanted": _in_world(site, data["wanted"]),
        "goal": [round(v, 4) for v in site.to_world(*site.lot.goal)],
        "way": site.lot.way,
        "site": {
            "track": track_data(site.track),
            "line": [[round(float(v), 4) for v in box] for box in (line, bar)],
            "obstacles": obstacles,
        },
    }


def _in_world(site: Site, box: list[float]) -> list[float]:
    return [*(round(v, 4) for v in site.to_world(*box[:3])), *box[3:]]


def record(output: Path) -> None:
    ring = load_config(DistanceRingConfig, CONFIG_DIR / "distance_ring.yaml")
    nominal = nominal_conditions()
    steps, spaces, lots, drives = Steps(), [], {}, []
    used = 0
    ends: list[CompleteDrive] = []
    for seed in SHOWN:
        site, recorder = make_site(seed), Recorder()
        result, parking = run(seed, log=recorder)
        if parking is not None:
            recorder.park(site, parking)
        recorder.path["heading"] = np.unwrap(recorder.path["heading"]).tolist()
        # Rounded down, so that the page never shows more space than there is
        space = np.floor(np.array(recorder.spaces).ravel() / READING_M + 1e-4).astype(np.uint8)
        lots[f"any-{seed}"] = site_data(site, recorder.obstacles)
        drives.append(
            {
                "track": f"any-{seed}",
                "direction": site.direction,
                "end": result.end,
                "score": 100 * (result.end == "parked"),
                "distance": 0,
                "center": 0,
                "path": steps.add(recorder.path),
                "aid": used,
            }
        )
        used += len(space)
        spaces.append(space)
        ends.append(result)
        print(seed, result.kind, result.way, result.end)
    entry = {"score": round(float(np.mean([d["score"] for d in drives])), 1), "drives": drives}
    paths = steps.tobytes()
    data: dict[str, Any] = {
        "way": "any",
        "run": "models/parking_car.npz",
        "period": 1 / nominal.car.control_rate_hz,
        "headingStep": HEADING_STEP_RAD,
        "steeringSteps": STEERING_STEPS,
        "readingStep": READING_M,
        "pathBytes": len(paths),
        "road": road_data(nominal.track),
        "aid": {
            "angles": [round(2 * math.pi * i / ring.sensors, 4) for i in range(ring.sensors)],
            "limits": list(ring.level_limits_m),
            "body": [ring.center_forward_m, ring.half_length_m, ring.half_width_m],
        },
        "lots": lots,
        "population": 1,
        "numbers": [0],
        "stats": [],
        "generations": [{"cars": [{**entry, "parents": []}], "expert": []}],
        "showcase": [entry],
        "test": None,
    }
    output.mkdir(parents=True, exist_ok=True)
    meta = json.dumps(data, separators=(",", ":"))
    (output / "complete.json").write_text(meta, encoding="utf-8")
    packed = gzip.compress(paths + np.concatenate(spaces).tobytes(), mtime=0)
    (output / "complete.bin").write_bytes(packed)
    size = (len(meta) + len(packed)) / 1e3
    print(f"saved {output}/complete.*, {size:.0f} kB, {dict(Counter(r.end for r in ends))}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("test", type=Path, nargs="?")
    args = parser.parse_args()
    record(REPLAYS)
    if args.test:
        result = json.loads(args.test.read_text(encoding="utf-8"))
        kept = {k: v for k, v in result.items() if k not in ("failed", "git_commit")}
        path = DATA.with_name("complete.json")
        path.write_text(json.dumps(kept, indent=1) + "\n", encoding="utf-8")
        print(f"saved {path}")


if __name__ == "__main__":
    main()
