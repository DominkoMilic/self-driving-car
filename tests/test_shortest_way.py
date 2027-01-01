import numpy as np
import pytest

from ml.shortest_way import shortest_way_m

RADIUS = 0.4


def way(forward: float, left: float, turn: float) -> float:
    return float(shortest_way_m(np.array(forward), np.array(left), np.array(turn), RADIUS))


def move(x, y, heading, length, curvature):
    """Drive along a straight line or a circle."""
    after = heading + length * curvature
    if curvature == 0:
        return x + length * np.cos(heading), y + length * np.sin(heading), after
    return (
        x + (np.sin(after) - np.sin(heading)) / curvature,
        y - (np.cos(after) - np.cos(heading)) / curvature,
        after,
    )


def from_here(x, y, heading, places):
    """Shortest way from a place to the origin."""
    cos, sin = np.cos(heading), np.sin(heading)
    return shortest_way_m(-x * cos - y * sin, x * sin - y * cos, -heading, places)


def test_simple_ways_have_the_length_that_anyone_can_check() -> None:
    assert way(0, 0, 0) == pytest.approx(0, abs=1e-9)
    assert way(1.5, 0, 0) == pytest.approx(1.5)
    assert way(-1.5, 0, 0) == pytest.approx(1.5)
    assert way(RADIUS, RADIUS, np.pi / 2) == pytest.approx(RADIUS * np.pi / 2)
    assert way(-RADIUS, RADIUS, -np.pi / 2) == pytest.approx(RADIUS * np.pi / 2)
    assert way(0, 0.05, 0) > 0.2  # a small step sideways takes a lot of driving


def test_every_step_of_the_way_is_as_short_as_possible() -> None:
    """The length falls by one step for the best movement, and never faster for any other.

    Together with length 0 at the goal this is only true for the shortest way.
    """
    rng = np.random.default_rng(0)
    n, step = 4000, 1e-4
    x, y = rng.uniform(-1.5, 1.5, (2, n))
    heading = rng.uniform(-np.pi, np.pi, n)
    here = from_here(x, y, heading, RADIUS)
    assert np.isfinite(here).all()
    nexts = np.array(
        [
            from_here(*move(x, y, heading, sign * step, curvature), RADIUS)
            for sign in (1, -1)
            for curvature in (0.0, 1 / RADIUS, -1 / RADIUS)
        ]
    )
    gain = (here - nexts.min(axis=0)) / step
    assert gain.max() < 1 + 1e-3
    assert gain.min() > 1 - 1e-2


def test_mirrored_and_reversed_ways_are_equally_long() -> None:
    rng = np.random.default_rng(1)
    x, y, turn = rng.uniform(-1.5, 1.5, (3, 500))
    there = shortest_way_m(x, y, turn, RADIUS)
    np.testing.assert_allclose(shortest_way_m(x, -y, -turn, RADIUS), there, atol=1e-9)
    np.testing.assert_allclose(shortest_way_m(-x, y, -turn, RADIUS), there, atol=1e-9)
    assert (there >= np.hypot(x, y) - 1e-9).all()
    assert (there >= RADIUS * np.abs(turn) - 1e-9).all()
