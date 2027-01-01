"""What a ring of distance sensors says about the space around the car and about its path.

Each sensor has one or more zones. A zone covers a slice of the circle and only reports the
nearest distance in it, not where in the slice it is. So the obstacle is assumed to be at the
worst place of the slice. More zones mean thinner slices and fewer needless stops.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

from car.config import CarConfig, DistanceRingConfig
from car.interfaces import DistanceRing

PLACES_PER_SLICE = 9  # directions inside a slice where the obstacle may be
STRAIGHT_RAD = 1e-4  # smaller wheel angles count as straight


@dataclass(frozen=True)
class Zone:
    """One slice that is measured: where its sensor is, and the middle of its directions."""

    forward_m: float
    left_m: float
    angle_rad: float  # 0 = ahead, positive = left


def ring_zones(config: DistanceRingConfig) -> list[Zone]:
    """Sensors on the ellipse, each looking away from the middle of the car."""
    zones = []
    for i in range(config.sensors):
        angle = 2 * math.pi * i / config.sensors
        cos, sin = math.cos(angle), math.sin(angle)
        radius = 1 / math.hypot(cos / config.half_length_m, sin / config.half_width_m)
        place = (config.center_forward_m + radius * cos, radius * sin)
        for k in range(config.zones):
            aside = (k - (config.zones - 1) / 2) * slice_rad(config)
            zones.append(Zone(*place, angle + aside))
    return zones


def slice_rad(config: DistanceRingConfig) -> float:
    """Width of one zone. Sensors see more than their share of the circle, so they overlap."""
    return config.view_rad / config.zones


def body_gap_m(x: float, y: float, config: DistanceRingConfig) -> float:
    """Free space between the car's body, seen as a rectangle, and a point."""
    beyond_x = max(abs(x - config.center_forward_m) - config.half_length_m, 0.0)
    beyond_y = max(abs(y) - config.half_width_m, 0.0)
    return math.hypot(beyond_x, beyond_y)


def free_space_m(
    readings: Sequence[float | None], config: DistanceRingConfig
) -> list[float | None]:
    """For every sensor, the free space from the body to the nearest thing that it sees.

    The sensors sit inside the corners of the body, so a reading alone is not this distance.
    The maximum range means that nothing was seen, None that the sensor does not work.
    """
    zones = ring_zones(config)
    spaces: list[float | None] = []
    for first in range(0, len(zones), config.zones):
        own = slice(first, first + config.zones)
        values = [r for r in readings[own] if is_valid(r)]
        if len(values) < config.zones:
            spaces.append(None)
            continue
        places = possible_places(values, zones[own], config)
        spaces.append(
            min((body_gap_m(x, y, config) for x, y in places), default=config.max_range_m)
        )
    return spaces


def warning_level(space_m: float, config: DistanceRingConfig) -> int:
    """0 when the way is free, up to the number of limits when something is very close."""
    return sum(space_m <= limit for limit in config.level_limits_m)


class PathSensor:
    """Implements DistanceSensor with a ring: free distance along the curve being driven."""

    def __init__(self, ring: DistanceRing, config: DistanceRingConfig, car: CarConfig) -> None:
        self._ring = ring
        self._config = config
        self._car = car
        self._zones = ring_zones(config)

    def read(self, steering: float, backwards: bool = False) -> float | None:
        """Metres until the car would touch something. None if any zone gives no valid value."""
        readings = self._ring.read()
        if len(readings) != len(self._zones) or not all(map(is_valid, readings)):
            return None
        c = self._config
        wheel_rad = min(max(steering, -1.0), 1.0) * self._car.max_steer_rad
        free = c.max_range_m
        for x, y in possible_places(readings, self._zones, c):
            distance = free_path_m(x, y, wheel_rad, self._car.wheelbase_m, c, backwards)
            if distance is not None:
                free = min(free, distance)
        return free


def is_valid(reading: float | None) -> bool:
    return reading is not None and math.isfinite(reading) and reading >= 0.0


def possible_places(
    readings: Sequence[float], zones: Sequence[Zone], config: DistanceRingConfig
) -> list[tuple[float, float]]:
    """Every place, forward and left of the rear axle, where a sensor may have seen something."""
    places = []
    for zone, reading in zip(zones, readings, strict=True):
        if reading >= config.max_range_m:
            continue  # nothing there
        for i in range(PLACES_PER_SLICE):
            angle = zone.angle_rad + slice_rad(config) * (i / (PLACES_PER_SLICE - 1) - 0.5)
            x = zone.forward_m + reading * math.cos(angle)
            places.append((x, zone.left_m + reading * math.sin(angle)))
    return places


def free_path_m(
    x: float,
    y: float,
    wheel_rad: float,
    wheelbase_m: float,
    config: DistanceRingConfig,
    backwards: bool = False,
) -> float | None:
    """How far the car can drive on its curve before its body reaches a point.

    None means it never does. With turned wheels every part of the car moves on a circle around
    one point beside the rear axle. So the front swings out sideways, also when driving backwards.
    """
    front = config.center_forward_m + config.half_length_m
    rear = config.center_forward_m - config.half_length_m
    side = config.half_width_m
    if rear <= x <= front and abs(y) <= side:
        return 0.0
    if not (rear <= x <= front and abs(y) <= side + config.clearance_m):
        side += config.clearance_m  # anything already closer than this must not be touched
    if abs(wheel_rad) < STRAIGHT_RAD:
        if abs(y) >= side:
            return None
        distance = rear - x if backwards else x - front
        return distance if distance >= 0.0 else None

    # Seen from the car, the point moves on a circle around the turning point
    turning_y = wheelbase_m / math.tan(wheel_rad)
    reach = math.hypot(x, y - turning_y)
    start = math.atan2(y - turning_y, x)
    way = math.copysign(1.0, wheel_rad) * (-1.0 if backwards else 1.0)
    turns = [
        (start - math.atan2(edge_y - turning_y, edge_x)) * way % (2 * math.pi)
        for edge_x, edge_y in crossings(reach, turning_y, rear, front, side)
    ]
    return min(turns) * abs(turning_y) if turns else None


def crossings(
    reach: float, turning_y: float, rear: float, front: float, side: float
) -> list[tuple[float, float]]:
    """Where a circle around the turning point crosses the outline of the car."""
    places = []
    for x in (rear, front):
        if reach >= abs(x):
            across = math.sqrt(reach**2 - x**2)
            places += [(x, y) for y in (turning_y - across, turning_y + across) if abs(y) <= side]
    for y in (-side, side):
        if reach >= abs(y - turning_y):
            along = math.sqrt(reach**2 - (y - turning_y) ** 2)
            places += [(x, y) for x in (-along, along) if rear <= x <= front]
    return places
