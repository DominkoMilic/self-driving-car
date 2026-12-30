import dataclasses

import numpy as np
import pytest

from car.config import CONFIG_DIR, TrackConfig, load_config
from sim.track import Track, generate_track

CONFIG = load_config(TrackConfig, CONFIG_DIR / "track.yaml")
SEEDS = range(200)


@pytest.fixture(scope="module")
def tracks() -> list[Track]:
    return [generate_track(seed, CONFIG) for seed in SEEDS]


def curve_radii(points: np.ndarray, step: int = 5) -> np.ndarray:
    """Radius of the circle through each point and its neighbours `step` points away."""
    before, after = np.roll(points, step, axis=0), np.roll(points, -step, axis=0)
    a, b, c = points - before, after - points, after - before
    cross = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    sides = np.prod([np.linalg.norm(v, axis=1) for v in (a, b, c)], axis=0)
    return sides / np.maximum(2 * np.abs(cross), 1e-12)


def test_points_are_equally_spaced(tracks: list[Track]) -> None:
    for track in tracks:
        points = track.centerline
        assert points.shape == (CONFIG.centerline_points, 2)
        spacing = np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1)
        assert spacing.max() / spacing.min() < 1.001


def test_curves_are_not_too_tight(tracks: list[Track]) -> None:
    # 0.5% allowance: this estimate uses the resampled points, not the exact curve.
    for track in tracks:
        assert curve_radii(track.centerline).min() >= CONFIG.min_curve_radius_m * 0.995


def test_distant_parts_keep_their_distance(tracks: list[Track]) -> None:
    index = np.arange(CONFIG.centerline_points)
    steps = np.abs(index[:, None] - index)
    steps = np.minimum(steps, len(index) - steps)
    for track in tracks:
        x, y = track.centerline.T
        squared = (x[:, None] - x) ** 2 + (y[:, None] - y) ** 2
        distant = steps * track.length_m / len(index) > CONFIG.separation_ignore_m
        assert squared[distant].min() >= CONFIG.min_separation_m**2


def test_road_fits_in_the_world(tracks: list[Track]) -> None:
    for track in tracks:
        edge = np.abs(track.centerline).max() + CONFIG.road_width_m / 2
        assert edge <= CONFIG.world_size_m / 2


def test_same_seed_gives_same_track(tracks: list[Track]) -> None:
    for seed in (0, 1, 199):
        again = generate_track(seed, CONFIG)
        assert np.array_equal(again.centerline, tracks[seed].centerline)
    assert not np.array_equal(tracks[0].centerline, tracks[1].centerline)


def test_impossible_limits_raise_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sim.track.MAX_ATTEMPTS", 20)
    impossible = dataclasses.replace(CONFIG, world_size_m=1.0)
    with pytest.raises(RuntimeError, match="no valid track"):
        generate_track(0, impossible)


@pytest.mark.parametrize("offset", [-0.3, -0.1, 0.0, 0.1, 0.3])
def test_locate_recovers_progress_and_signed_distance(tracks: list[Track], offset: float) -> None:
    for track in tracks[:20]:
        for progress in np.linspace(0.0, track.length_m, 25, endpoint=False):
            x, y, heading = track.pose_at(progress)
            # A positive offset moves to the left of the direction of travel.
            position = track.locate(x - offset * np.sin(heading), y + offset * np.cos(heading))
            gap = (position.progress_m - progress + track.length_m / 2) % track.length_m
            assert position.center_error_m == pytest.approx(offset, abs=1e-3)
            assert position.road_heading_rad == pytest.approx(heading, abs=0.05) or abs(
                abs(position.road_heading_rad - heading) - 2 * np.pi
            ) == pytest.approx(0.0, abs=0.05)
            assert gap - track.length_m / 2 == pytest.approx(0.0, abs=0.02)


def test_centre_of_the_track_is_on_the_left(tracks: list[Track]) -> None:
    for track in tracks:
        assert track.locate(0.0, 0.0).center_error_m > 0


def test_off_track_starts_at_half_a_road_width(tracks: list[Track]) -> None:
    for track in tracks[:20]:
        x, y, heading = track.pose_at(1.0)
        for side in (-1, 1):
            for distance, expected in ((0.24, False), (0.26, True)):
                px = x - side * distance * np.sin(heading)
                py = y + side * distance * np.cos(heading)
                assert track.is_off_track(px, py) is expected
