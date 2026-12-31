from pathlib import Path

import cv2
import pytest
import torch

from car.config import CONFIG_DIR, CameraConfig, CarConfig, TrackConfig, load_config
from car.interfaces import Command
from ml import evaluate
from ml.dataset import SEED_RANGES
from ml.evaluate import (
    VALIDATION_SEEDS,
    Drive,
    choose_for_video,
    drive,
    drive_all,
    expert_policy,
    summarise,
    write_video,
)
from ml.model import PilotNet
from sim.expert import Expert
from sim.track import generate_track
from sim.world import World

CAR = load_config(CarConfig, CONFIG_DIR / "car.yaml")
CAMERA = load_config(CameraConfig, CONFIG_DIR / "camera.yaml")
TRACK = load_config(TrackConfig, CONFIG_DIR / "track.yaml")


@pytest.fixture(scope="module")
def world() -> World:
    return World(generate_track(0, TRACK), CAR, CAMERA, TRACK)


def example(seed: int, direction: int, end: str = "finished", error: float = 0.1) -> Drive:
    values = [0.0, 0.1, 0.2]
    errors = [0.0, 0.05, -error]
    return Drive(
        seed,
        direction,
        end,
        2,
        30.0,
        0.0,
        15.0,
        values,
        values,
        values,
        [0.0, 0.1, -0.1],
        values,
        errors,
    )


def test_only_validation_tracks_are_used_by_default() -> None:
    assert len(VALIDATION_SEEDS) == 20
    assert set(VALIDATION_SEEDS) <= set(SEED_RANGES["val"])


@pytest.mark.parametrize("direction", [1, -1])
def test_expert_finishes_in_both_directions(world: World, direction: int) -> None:
    policy = expert_policy(world, Expert(world.track, CAR, direction))
    result = drive(world, policy, seed=0, direction=direction, laps=1)
    assert (result.end, result.laps) == ("finished", 1)
    assert max(map(abs, result.center_error)) < 0.1
    assert len(result.x) == len(result.steering) == round(world.time_s * CAR.control_rate_hz)


def test_leaving_the_road_ends_the_run(world: World) -> None:
    result = drive(world, lambda frame: Command(1.0, 1.0), seed=0, direction=1)
    assert (result.end, result.laps) == ("off track", 0)
    assert len(result.x) < 100


def test_a_car_that_never_moves_hits_the_time_limit(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(evaluate, "TIME_LIMIT_S", 1.0)
    assert drive(world, lambda frame: Command(0.0, 0.0), 0, 1).end == "time limit"


def test_a_track_counts_only_when_both_directions_finish() -> None:
    drives = [example(1, 1), example(1, -1), example(2, 1), example(2, -1, "off track", 0.26)]
    summary = summarise(drives)
    assert (summary["tracks_finished"], summary["tracks"]) == (1, 2)
    assert (summary["runs_finished"], summary["off_track_count"]) == (3, 1)
    assert summary["max_center_error_m"] == 0.26
    run = summary["per_track"][0]["runs"][0]
    assert run["mean_center_error_m"] == pytest.approx(0.05)
    assert run["steering_change"] == pytest.approx(0.15)


def test_video_always_includes_the_worst_run() -> None:
    drives = [example(s, d) for s in range(5) for d in (1, -1)]
    drives[7] = example(3, -1, "off track", 0.26)
    chosen = choose_for_video(drives, 3)
    assert len(chosen) == 3 and chosen[-1] is drives[7]
    assert {d.direction for d in chosen[:2]} == {1, -1}


def test_network_drives_from_a_weights_file(tmp_path: Path) -> None:
    torch.manual_seed(0)
    torch.save(PilotNet().state_dict(), tmp_path / "weights.pt")
    drives = drive_all([10_100], str(tmp_path / "weights.pt"), "cpu")
    assert [d.direction for d in drives] == [1, -1]
    assert all(len(d.x) > 10 for d in drives)


def test_video_has_every_step(tmp_path: Path) -> None:
    path = write_video([example(0, 1)], tmp_path / "video.mp4", "test")
    video = cv2.VideoCapture(str(path))
    assert video.get(cv2.CAP_PROP_FRAME_COUNT) == 2 + 30  # the last step is held for 1.5 s


def test_every_use_of_the_final_tracks_is_written_down(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(evaluate, "TEST_USES", tmp_path / "uses.md")
    evaluate.record_test_use("a.pt", "first")
    evaluate.record_test_use("b.pt", "second")
    text = (tmp_path / "uses.md").read_text(encoding="utf-8")
    assert "`a.pt`" in text and "first" in text and "second" in text
