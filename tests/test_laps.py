import numpy as np
import pytest

from car.config import CONFIG_DIR, CarConfig, TrackConfig, load_config
from car.interfaces import Command
from sim.laps import LapCounter
from sim.physics import CarState, step
from sim.track import generate_track

LENGTH = 10.0


def drive(counter: LapCounter, start: float, end: float) -> int:
    """Move from one unwrapped distance to another in steps of about 0.05 m."""
    for distance in np.linspace(start, end, int(abs(end - start) / 0.05) + 2)[1:]:
        counter.update(distance % LENGTH)
    return counter.laps


@pytest.mark.parametrize("start", [0.0, 3.0, 9.99])
def test_a_lap_counts_only_after_a_full_circuit(start: float) -> None:
    counter = LapCounter(LENGTH, start)
    assert drive(counter, start, start + 9.9) == 0
    assert drive(counter, start + 9.9, start + 10.1) == 1
    assert drive(counter, start + 10.1, start + 20.1) == 2


def test_moving_back_and_forth_over_the_start_line_counts_nothing() -> None:
    counter = LapCounter(LENGTH, 0.0)
    for _ in range(5):
        drive(counter, -0.2, 0.2)
        drive(counter, 0.2, -0.2)
    assert counter.laps == 0


def test_driving_backwards_counts_nothing_and_must_be_made_up() -> None:
    counter = LapCounter(LENGTH, 0.0)
    assert drive(counter, 0.0, -25.0) == 0
    assert drive(counter, -25.0, 9.9) == 0
    assert drive(counter, 9.9, 10.1) == 1


def test_completed_laps_are_kept_when_reversing() -> None:
    counter = LapCounter(LENGTH, 0.0)
    drive(counter, 0.0, 10.1)
    assert drive(counter, 10.1, 9.5) == 1
    assert drive(counter, 9.5, 10.5) == 1


def test_same_seed_and_commands_reproduce_the_same_run() -> None:
    car = load_config(CarConfig, CONFIG_DIR / "car.yaml")
    track_config = load_config(TrackConfig, CONFIG_DIR / "track.yaml")
    steering = np.random.default_rng(7).uniform(-1, 1, 100)

    def run() -> list[tuple[CarState, float, float]]:
        track = generate_track(42, track_config)
        state = CarState(*track.pose_at(0.0))
        history = []
        for value in steering:
            for _ in range(5):
                state = step(state, Command(float(value), 1.0), car)
            position = track.locate(state.x_m, state.y_m)
            history.append((state, position.progress_m, position.center_error_m))
        return history

    assert run() == run()


def test_a_clockwise_counter_counts_decreasing_progress_as_forward() -> None:
    counter = LapCounter(10.0, 0.0, direction=-1)
    assert counter.update(8.0) == 0  # 2 m backwards along the line, forwards for this run
    assert counter.distance_m == pytest.approx(2.0)
    for progress in (6.0, 4.0, 2.0):
        assert counter.update(progress) == 0
    assert counter.update(0.0) == 1
    assert counter.distance_m == pytest.approx(10.0)
    assert counter.update(1.0) == 1  # a step the wrong way does not remove a lap
    assert counter.distance_m == pytest.approx(9.0)


def test_a_counter_rejects_a_direction_that_is_not_one_or_minus_one() -> None:
    with pytest.raises(ValueError):
        LapCounter(10.0, 0.0, direction=0)
