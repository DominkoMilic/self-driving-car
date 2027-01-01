"""How far a car must drive at least to get from one place to another, if nothing is in the way.

A car cannot move sideways or turn on the spot, so this is longer than the straight distance. The
shortest way always consists of at most five parts: curves with the tightest circle and straight
lines, forwards or backwards. Reeds and Shepp (1990, "Optimal paths for a car that goes both
forwards and backwards") proved which combinations are enough. The numbers in the comments are those
of their formulas. All lengths here are for a circle with radius 1, where a curve is as long as its
angle.
"""

from collections.abc import Callable

import numpy as np

Solution = tuple[np.ndarray, np.ndarray]  # length and whether this combination is possible
ROUNDING = 1e-9


def shortest_way_m(
    forward_m: np.ndarray, left_m: np.ndarray, turn_rad: np.ndarray, radius_m: float
) -> np.ndarray:
    """Least driving distance to a place seen from the car, with `radius_m` as tightest circle."""
    x, y = np.asarray(forward_m, float) / radius_m, np.asarray(left_m, float) / radius_m
    turn = np.asarray(turn_rad, float)
    # The same way driven from the goal to the car is as long
    xb = x * np.cos(turn) + y * np.sin(turn)
    yb = x * np.sin(turn) - y * np.cos(turn)
    best = np.full(np.broadcast(x, y, turn).shape, np.inf)
    for formula, both_ends in FORMULAS:
        for px, py in ((x, y), (xb, yb)) if both_ends else ((x, y),):
            # As it is, backwards instead of forwards, left instead of right, and both
            for a, b, c in ((1, 1, 1), (-1, 1, -1), (1, -1, -1), (-1, -1, 1)):
                with np.errstate(invalid="ignore"):
                    length, possible = formula(a * px, b * py, c * turn)
                best = np.where(possible & (length < best), length, best)
    return best * radius_m


def _wrap(angle: np.ndarray) -> np.ndarray:
    """Between -pi and pi."""
    return np.remainder(angle + np.pi, 2 * np.pi) - np.pi


def _positive(angle: np.ndarray) -> np.ndarray:
    return angle >= -ROUNDING


def _same_side(x: np.ndarray, y: np.ndarray, turn: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Between the middles of two left circles, at the start and at the end."""
    return x - np.sin(turn), y - 1 + np.cos(turn)


def _other_side(x: np.ndarray, y: np.ndarray, turn: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Between the middle of a left circle at the start and of a right circle at the end."""
    return x + np.sin(turn), y - 1 - np.cos(turn)


def _left_straight_left(x: np.ndarray, y: np.ndarray, turn: np.ndarray) -> Solution:  # 8.1
    dx, dy = _same_side(x, y, turn)
    first = np.arctan2(dy, dx)
    last = _wrap(turn - first)
    return np.hypot(dx, dy) + abs(first) + abs(last), _positive(first) & _positive(last)


def _left_straight_right(x: np.ndarray, y: np.ndarray, turn: np.ndarray) -> Solution:  # 8.2
    dx, dy = _other_side(x, y, turn)
    straight = np.sqrt(dx**2 + dy**2 - 4)
    first = _wrap(np.arctan2(dy, dx) + np.arctan2(2, straight))
    last = _wrap(first - turn)
    possible = (straight >= 0) & _positive(first) & _positive(last)
    return straight + abs(first) + abs(last), possible


def _three_curves(x: np.ndarray, y: np.ndarray, turn: np.ndarray) -> Solution:  # 8.3 and 8.4
    dx, dy = _same_side(x, y, turn)
    middle = -2 * np.arcsin(np.hypot(dx, dy) / 4)
    first = _wrap(np.arctan2(dy, dx) + middle / 2 + np.pi)
    last = _wrap(turn - first + middle)
    return abs(first) + abs(middle) + abs(last), np.isfinite(middle) & _positive(first)


def _outer_curves(
    u: np.ndarray, v: np.ndarray, dx: np.ndarray, dy: np.ndarray, turn: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """First and last of four curves, when the two in the middle are known."""
    delta = _wrap(u - v)
    a = np.sin(u) - np.sin(delta)
    b = np.cos(u) - np.cos(delta) - 1
    angle = np.arctan2(dy * a - dx * b, dx * a + dy * b)
    opposite = 2 * (np.cos(delta) - np.cos(v) - np.cos(u)) + 3 < 0
    first = _wrap(np.where(opposite, angle + np.pi, angle))
    return first, _wrap(first - u + v - turn)


def _four_curves(x: np.ndarray, y: np.ndarray, turn: np.ndarray) -> Solution:  # 8.7
    dx, dy = _other_side(x, y, turn)
    middle = np.arccos((2 + np.hypot(dx, dy)) / 4)
    first, last = _outer_curves(middle, -middle, dx, dy, turn)
    possible = np.isfinite(middle) & _positive(first) & _positive(-last)
    return abs(first) + 2 * abs(middle) + abs(last), possible


def _four_curves_back_in_the_middle(
    x: np.ndarray, y: np.ndarray, turn: np.ndarray
) -> Solution:  # 8.8
    dx, dy = _other_side(x, y, turn)
    cos = (20 - dx**2 - dy**2) / 16
    middle = -np.arccos(cos)
    first, last = _outer_curves(middle, middle, dx, dy, turn)
    possible = (cos >= 0) & np.isfinite(middle) & _positive(first) & _positive(last)
    return abs(first) + 2 * abs(middle) + abs(last), possible


def _quarter_then_straight_left(x: np.ndarray, y: np.ndarray, turn: np.ndarray) -> Solution:  # 8.9
    dx, dy = _same_side(x, y, turn)
    root = np.sqrt(dx**2 + dy**2 - 4)
    straight = 2 - root
    first = _wrap(np.arctan2(dy, dx) + np.arctan2(root, -2))
    last = _wrap(turn - np.pi / 2 - first)
    possible = _positive(first) & _positive(-straight) & _positive(-last)
    return abs(first) + np.pi / 2 + abs(straight) + abs(last), possible


def _quarter_then_straight_right(
    x: np.ndarray, y: np.ndarray, turn: np.ndarray
) -> Solution:  # 8.10
    dx, dy = _other_side(x, y, turn)
    straight = 2 - np.hypot(dx, dy)
    first = np.arctan2(dx, -dy)
    last = _wrap(first + np.pi / 2 - turn)
    possible = _positive(first) & _positive(-straight) & _positive(-last)
    return abs(first) + np.pi / 2 + abs(straight) + abs(last), possible


def _two_quarters(x: np.ndarray, y: np.ndarray, turn: np.ndarray) -> Solution:  # 8.11
    dx, dy = _other_side(x, y, turn)
    straight = 4 - np.sqrt(dx**2 + dy**2 - 4)
    first = _wrap(np.arctan2((4 - straight) * dx - 2 * dy, -2 * dx + (straight - 4) * dy))
    last = _wrap(first - turn)
    possible = _positive(-straight) & _positive(first) & _positive(last)
    return abs(first) + np.pi + abs(straight) + abs(last), possible


# Every formula, and whether the way from the goal to the car is another combination
FORMULAS: list[tuple[Callable[..., Solution], bool]] = [
    (_left_straight_left, False),
    (_left_straight_right, False),
    (_three_curves, True),
    (_four_curves, False),
    (_four_curves_back_in_the_middle, False),
    (_quarter_then_straight_left, True),
    (_quarter_then_straight_right, True),
    (_two_quarters, False),
]
