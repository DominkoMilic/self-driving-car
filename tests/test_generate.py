import itertools
from pathlib import Path

import numpy as np
import pytest
import torch

from car.config import CONFIG_DIR, CameraConfig, CarConfig, TrackConfig, load_config
from car.interfaces import Command
from ml.dataset import SEED_RANGES, Run, load_run
from ml.model import PilotNet
from sim.expert import Expert
from sim.track import generate_track
from sim.world import World
from tools.generate import drive_run, generate

CAR = load_config(CarConfig, CONFIG_DIR / "car.yaml")
CAMERA = load_config(CameraConfig, CONFIG_DIR / "camera.yaml")
TRACK = load_config(TrackConfig, CONFIG_DIR / "track.yaml")


@pytest.fixture(scope="module")
def runs(tmp_path_factory: pytest.TempPathFactory) -> list[Run]:
    output = tmp_path_factory.mktemp("data") / "val"
    generate("val", 450, output, noise_std=0.05)
    return [load_run(path) for path in sorted(output.iterdir())]


def test_seed_ranges_never_overlap() -> None:
    for a, b in itertools.combinations(SEED_RANGES.values(), 2):
        assert not set(a) & set(b)


def test_exact_frame_count_from_different_tracks_in_both_directions(runs: list[Run]) -> None:
    assert sum(len(run.rows) for run in runs) == 450
    seeds = [run.meta["track_seed"] for run in runs]
    assert len(set(seeds)) == len(seeds)
    assert set(seeds) <= set(SEED_RANGES["val"])
    directions = [run.meta["direction"] for run in runs]
    assert directions[:4] == ["counter-clockwise", "clockwise"] * 2


def test_label_is_the_clean_steering_for_the_state_in_the_image(runs: list[Run]) -> None:
    """Replay each run from its applied steering and ask the expert again at every frame."""
    for run in runs:
        track = generate_track(run.meta["track_seed"], TRACK)
        direction = 1 if run.meta["direction"] == "counter-clockwise" else -1
        world = World(track, CAR, CAMERA, TRACK)
        world.reset(**run.meta["start"], direction=direction)
        expert = Expert(track, CAR, direction)
        for row in run.rows:
            clean = expert.command(world.state, world.position)
            assert row.steering_label == pytest.approx(clean.steering, abs=1e-3)
            assert row.center_error == pytest.approx(world.center_error_m, abs=1e-3)
            assert row.heading_error == pytest.approx(world.heading_error_rad, abs=1e-2)
            if row.frame % 40 == 0:
                difference = run.image(row.frame).astype(int) - world.read().image
                assert np.abs(difference).mean() < 2  # JPEG loss only
            world.apply(Command(steering=row.steering_applied, speed=clean.speed))
            world.advance(1 / CAR.control_rate_hz)


def test_noise_is_applied_but_not_in_the_label(runs: list[Run]) -> None:
    rows = [row for run in runs for row in run.rows]
    noise = np.array([row.steering_applied - row.steering_label for row in rows])
    assert 0.05 < noise.std() < 0.2
    assert abs(noise.mean()) < 0.06


def test_leaving_the_road_ends_the_run_and_drops_half_a_second() -> None:
    track = generate_track(0, TRACK)
    world = World(track, CAR, CAMERA, TRACK)
    world.reset()
    samples, left_road = drive_run(
        world, Expert(track, CAR), np.random.default_rng(0), noise_std=2.0, period_s=0.05
    )
    assert left_road
    # The state after the last step was off the road; 10 samples (0.5 s) before it are gone.
    assert samples[-1].t == pytest.approx(world.time_s - 11 * 0.05)
    assert all(abs(s.center_error) <= TRACK.road_width_m / 2 for s in samples)


def test_existing_data_is_never_mixed_or_overwritten(tmp_path: Path) -> None:
    (tmp_path / "something").mkdir()
    with pytest.raises(SystemExit, match="already contains data"):
        generate("val", 10, tmp_path, noise_std=0.05)


def test_without_recovery_the_expert_starts_in_the_centre_and_stays_there(tmp_path: Path) -> None:
    generate("val", 200, tmp_path / "val", noise_std=0.05, recovery=False)
    for path in (tmp_path / "val").iterdir():
        rows = load_run(path).rows
        assert rows[0].center_error == pytest.approx(0.0, abs=1e-3)
        assert all(row.steering_applied == row.steering_label for row in rows)
        assert max(abs(row.center_error) for row in rows) < 0.05


def test_dagger_lets_the_network_drive_and_records_what_the_expert_would_do(
    tmp_path: Path,
) -> None:
    weights = tmp_path / "weights.pt"
    torch.manual_seed(3)  # random weights steer up to 0.22, which is too much for this test
    torch.save(PilotNet().state_dict(), weights)
    generate("val", 100, tmp_path / "val", 0.0, randomized=True, driver=weights, skip_tracks=7)
    run = load_run(min((tmp_path / "val").iterdir()))
    assert run.meta["track_seed"] == SEED_RANGES["val"][7]
    assert run.meta["randomized"]
    # An untrained network steers almost straight, the expert corrects the bad start.
    applied, label = (
        np.array([getattr(row, name) for row in run.rows])
        for name in ("steering_applied", "steering_label")
    )
    assert np.abs(applied).max() < 0.2
    assert np.abs(label - applied).max() > 0.2
