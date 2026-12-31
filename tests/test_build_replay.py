import numpy as np
import pytest

from tools.build_replay import HEADING_STEP_RAD, SHOWCASE, STEERING_STEPS, Steps, unpack


def random_drive(seed: int, steps: int) -> dict[str, list[float]]:
    rng = np.random.default_rng(seed)
    heading = 3.0 + np.cumsum(rng.uniform(-0.05, 0.05, steps))
    return {
        "x": (2 + np.cumsum(0.06 * np.cos(heading))).tolist(),
        "y": (-1 + np.cumsum(0.06 * np.sin(heading))).tolist(),
        "heading": heading.tolist(),
        "steering": rng.uniform(-1, 1, steps).tolist(),
    }


def test_packed_paths_match_the_saved_drives() -> None:
    drives = [random_drive(seed, steps) for seed, steps in ((0, 400), (1, 1), (2, 37))]
    steps = Steps()
    positions = [steps.add(d) for d in drives]
    packed = steps.tobytes()
    for d, position in zip(drives, positions, strict=True):
        path = unpack(packed, position)
        assert len(path) == len(d["x"])
        limits = (0.0005, 0.0005, HEADING_STEP_RAD / 2, 0.5 / STEERING_STEPS)
        for column, (name, limit) in enumerate(zip(d, limits, strict=True)):
            np.testing.assert_allclose(path[:, column], d[name], atol=limit + 1e-9, rtol=0)


def test_a_jump_is_refused_instead_of_shown_wrongly() -> None:
    d = random_drive(0, 10)
    d["x"][5] += 1.0
    with pytest.raises(ValueError, match="too large"):
        Steps().add(d)


def test_showcase_uses_validation_tracks_not_used_by_the_driving_test() -> None:
    seeds = [seed for seed, _ in SHOWCASE]
    assert all(10_120 <= seed < 11_000 for seed in seeds)
    assert len(set(seeds)) == len(seeds)
