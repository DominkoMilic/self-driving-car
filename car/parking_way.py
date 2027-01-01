"""Which way a car parks, decided from the space that it was told.

A slanted space opens towards one side of the lane. A car that comes from there drives in forwards.
Coming from the other side it drives past and reverses in. At a right angle both are possible. Then
the car reverses, because this makes leaving the space easier and safer, unless it was told to do
otherwise. Between two cars beside the lane there is only one way.
"""

import math

RIGHT_ANGLE_RAD = math.radians(5)  # a space counts as being at a right angle up to this difference


def possible_ways(angle_rad: float) -> tuple[str, ...]:
    """The best one first.

    `angle_rad`: between the lane, in the direction in which the car drives, and the long side of
    the space, seen from the lane into the space. 0 is a space beside the lane.
    """
    angle = abs(math.remainder(angle_rad, 2 * math.pi))
    if min(angle, math.pi - angle) < RIGHT_ANGLE_RAD:
        return ("sideways",)
    if abs(angle - math.pi / 2) < RIGHT_ANGLE_RAD:
        return ("backwards", "forwards")
    return ("forwards",) if angle < math.pi / 2 else ("backwards",)


def choose_way(angle_rad: float, wish: str | None = None) -> str:
    """The way to park. A `wish` that does not fit the space is refused, never tried."""
    ways = possible_ways(angle_rad)
    if wish and wish not in ways:
        raise ValueError(f"cannot park {wish} in this space, only {' or '.join(ways)}")
    return wish or ways[0]
