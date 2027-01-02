"""Simple obstacles, and a distance sensor that sees them."""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from car.camera_geometry import focal_length_px
from car.config import CameraConfig, DistanceRingConfig, DistanceSensorConfig
from car.surround import ring_zones, slice_rad
from sim.physics import CarState

# The body of the car around the rear axle centre. Assumed, to be measured in M11.
CAR_FRONT_M = 0.22
CAR_REAR_M = -0.05
CAR_HALF_WIDTH_M = 0.08

LONGER_THAN_THE_CAR_M = 0.5
NEAREST_DEPTH_M = 0.02  # closer points are drawn as if they were here


@dataclass(frozen=True)
class Obstacle:
    """An upright cylinder, like a can or a cone without its tip."""

    x_m: float
    y_m: float
    radius_m: float = 0.08
    height_m: float = 0.20
    colour: tuple[int, int, int] = (200, 90, 40)


def in_car_frame(obstacle: Obstacle, x: float, y: float, heading: float) -> tuple[float, float]:
    """Position of the obstacle's axis: forward and left of the rear axle centre."""
    dx, dy = obstacle.x_m - x, obstacle.y_m - y
    cos, sin = math.cos(heading), math.sin(heading)
    return dx * cos + dy * sin, -dx * sin + dy * cos


def gap_m(obstacle: Obstacle, state: CarState) -> float:
    """Free space between the car's body and the obstacle. Zero or less means contact."""
    forward, left = in_car_frame(obstacle, state.x_m, state.y_m, state.heading_rad)
    beyond_x = max(forward - CAR_FRONT_M, CAR_REAR_M - forward, 0.0)
    beyond_y = max(abs(left) - CAR_HALF_WIDTH_M, 0.0)
    return math.hypot(beyond_x, beyond_y) - obstacle.radius_m


class RaySensor:
    """One sensor on the front bumper. Implements DistanceSensor, but cannot look around bends."""

    def __init__(
        self,
        config: DistanceSensorConfig,
        obstacles: Sequence[Obstacle],
        car_state: Callable[[], CarState],
    ) -> None:
        self._config = config
        self._obstacles = obstacles
        self._car_state = car_state
        self._angles = np.linspace(-config.beam_rad / 2, config.beam_rad / 2, config.rays)

    def read(self, steering: float = 0.0, backwards: bool = False) -> float | None:
        """Distance from the sensor in metres. The maximum range means nothing was seen."""
        if backwards:
            return None  # it cannot see behind the car
        c = self._config
        place = (c.forward_offset_m, 0.0)
        return nearest_hit_m(self._obstacles, self._car_state(), place, self._angles, c.max_range_m)


class RingSensor:
    """Implements DistanceRing. Each zone reports the nearest hit in its slice."""

    def __init__(
        self,
        config: DistanceRingConfig,
        obstacles: Sequence[Obstacle],
        car_state: Callable[[], CarState],
    ) -> None:
        self._max_range_m = config.max_range_m
        self._obstacles = obstacles
        self._car_state = car_state
        self._zones = ring_zones(config)
        self._slice_rad = slice_rad(config)

    def read(self) -> list[float]:
        """Distances in metres. The maximum range means nothing was seen."""
        s = self._car_state()
        places = [
            (*in_car_frame(o, s.x_m, s.y_m, s.heading_rad), o.radius_m) for o in self._obstacles
        ]
        far = self._max_range_m + LONGER_THAN_THE_CAR_M
        places = [p for p in places if math.hypot(p[0], p[1]) - p[2] < far]  # only to be faster
        width = self._slice_rad
        readings = []
        for z in self._zones:
            hits = (
                nearest_in_slice_m(x - z.forward_m, y - z.left_m, radius, z.angle_rad, width)
                for x, y, radius in places
            )
            readings.append(min(hits, default=math.inf))
        return [min(reading, self._max_range_m) for reading in readings]


def nearest_in_slice_m(x: float, y: float, radius: float, angle: float, width: float) -> float:
    """Distance from the origin to the nearest point of a circle inside a slice of directions."""
    distance = math.hypot(x, y)
    if distance <= radius:
        return 0.0
    turn = math.remainder(math.atan2(y, x) - angle, 2 * math.pi)
    if abs(turn) <= width / 2:
        return distance - radius
    edge = angle + math.copysign(width / 2, turn)
    hit = ray_hit_m(x, y, radius, edge)
    return math.inf if hit is None else hit


def nearest_hit_m(
    obstacles: Sequence[Obstacle],
    state: CarState,
    place: tuple[float, float],
    angles: Sequence[float],
    max_range_m: float,
) -> float:
    """Shortest of several rays from one place on the car."""
    nearest = max_range_m
    for obstacle in obstacles:
        forward, left = in_car_frame(obstacle, state.x_m, state.y_m, state.heading_rad)
        for angle in angles:
            hit = ray_hit_m(forward - place[0], left - place[1], obstacle.radius_m, angle)
            if hit is not None:
                nearest = min(nearest, hit)
    return nearest


def ray_hit_m(forward: float, left: float, radius: float, angle: float) -> float | None:
    """Distance along a ray from the origin to a circle, or None if it misses."""
    if math.hypot(forward, left) <= radius:
        return 0.0
    along = forward * math.cos(angle) + left * math.sin(angle)
    aside = -forward * math.sin(angle) + left * math.cos(angle)
    if along <= 0.0 or abs(aside) > radius:
        return None
    return along - math.sqrt(radius**2 - aside**2)


def draw_obstacles(
    image: np.ndarray,
    obstacles: Sequence[Obstacle],
    camera: CameraConfig,
    x: float,
    y: float,
    heading: float,
) -> None:
    """Draw the obstacles into a camera image, in place, the farthest first."""
    placed = [(*in_car_frame(o, x, y, heading), o) for o in obstacles]
    for forward, left, obstacle in sorted(placed, key=lambda p: -p[0]):
        if forward - camera.forward_offset_m > obstacle.radius_m:  # all of it is ahead
            outline = cylinder_outline(forward, left, obstacle, camera)
            points = np.round(np.clip(outline, -2000, 2000) * 16).astype(np.int32)
            cv2.fillConvexPoly(image, points, obstacle.colour, cv2.LINE_AA, shift=4)


def cylinder_outline(
    forward: float, left: float, obstacle: Obstacle, camera: CameraConfig
) -> np.ndarray:
    """Image positions (column, row) around the visible shape of a cylinder."""
    around = np.linspace(0.0, 2 * math.pi, 24, endpoint=False)
    ahead = forward - camera.forward_offset_m + obstacle.radius_m * np.cos(around)
    ahead = np.tile(ahead, 2)
    sideways = np.tile(left + obstacle.radius_m * np.sin(around), 2)
    up = np.repeat([0.0, obstacle.height_m], len(around)) - camera.height_m

    cos, sin = math.cos(camera.pitch_down_rad), math.sin(camera.pitch_down_rad)
    depth = np.maximum(ahead * cos - up * sin, NEAREST_DEPTH_M)
    down = -ahead * sin - up * cos
    focal = focal_length_px(camera)
    columns = (camera.image_width_px - 1) / 2 - focal * sideways / depth
    rows = (camera.image_height_px - 1) / 2 + focal * down / depth
    return cv2.convexHull(np.column_stack((columns, rows)).astype(np.float32))[:, 0]
