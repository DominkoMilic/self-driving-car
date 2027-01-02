"""Driving around obstacles on the road, if there is room. Otherwise stopping before them.

The camera says where the road is (car/road.py), and the ring of distance sensors where things are.
Together they give a small map: how far along the road an obstacle is, and how much room it leaves
on both sides. On a free road, the driving network drives as before.

This is plain code and no network, so it is clear why the car chose a side. It only chooses the
path. Whether a command is safe is decided by the guard and the safety layer, in `Driver`.
"""

import math

import numpy as np

from car.config import CarConfig, DistanceRingConfig, GoAroundConfig
from car.interfaces import Command
from car.road import RoadMap
from car.surround import PLACES_PER_SLICE, ring_zones, slice_rad

CELL_M = 0.02  # two places in the same square of this size count as one
AGE_STEPS = 12  # a place where nothing was seen for so long is forgotten
LOOKS_THROUGH = 2  # a place is empty when this many looks went through it
STANDS_M = 0.001  # driving less than this in a step is standing
CHOICE_M = 0.01  # between two places across the road that are compared
THROUGH_M = 0.04  # a look ends this far behind a place to count as through it


class ObstacleMap:
    """Places around the car where something may be, from the last readings of the ring.

    A zone does not know where in its slice the thing is. So at first, it may be anywhere on an
    arc. But another zone, or the same one a moment later, looks through most of these places and
    sees nothing until far behind them. They are empty, and what is left is the real thing.
    """

    def __init__(self, ring: DistanceRingConfig) -> None:
        self._ring = ring
        zones = ring_zones(ring)
        self._from = np.array([(z.forward_m, z.left_m) for z in zones])
        self._angle = np.array([z.angle_rad for z in zones])
        self._half = slice_rad(ring) / 2
        across = np.linspace(-self._half, self._half, PLACES_PER_SLICE)
        angles = self._angle[:, None] + across
        self._fan = np.stack([np.cos(angles), np.sin(angles)], axis=-1)
        self.places = np.zeros((0, 2))  # forward and left of the rear axle
        self._age = np.zeros(0, dtype=int)
        self._through = np.zeros(0, dtype=int)

    def moved(self, forward_m: float, left_m: float, turned_rad: float) -> None:
        cos, sin = math.cos(turned_rad), math.sin(turned_rad)
        x, y = self.places[:, 0] - forward_m, self.places[:, 1] - left_m
        self.places = np.stack([x * cos + y * sin, y * cos - x * sin], axis=1)

    def look(self, readings: np.ndarray) -> np.ndarray:
        """Add the new readings. Returns the places where something may be."""
        hit = readings < self._ring.max_range_m
        new = self._from[hit, None] + readings[hit, None, None] * self._fan[hit]
        new = new.reshape(-1, 2)
        # The newest comes first and stays, but what was seen of a place before still counts
        places = np.concatenate([new, self.places])
        age = np.concatenate([np.zeros(len(new), dtype=int), self._age + 1])
        through = np.concatenate([np.zeros(len(new), dtype=int), self._through])
        cells = np.round(places / CELL_M).astype(int)
        keys = cells[:, 0] * 100_003 + cells[:, 1]
        _, first, cell = np.unique(keys, return_index=True, return_inverse=True)
        most = np.zeros(len(first), dtype=int)
        np.maximum.at(most, cell, through)
        places, age = places[first], age[first]
        through = most + self._looked_through(places, readings)
        kept = (age <= AGE_STEPS) & (through < LOOKS_THROUGH)
        self.places, self._age = places[age <= AGE_STEPS], age[age <= AGE_STEPS]
        self._through = np.minimum(through[age <= AGE_STEPS], LOOKS_THROUGH)
        return places[kept]

    def _looked_through(self, places: np.ndarray, readings: np.ndarray) -> np.ndarray:
        """How many zones see something only behind each place."""
        offset = places[:, None] - self._from[None]
        far = np.hypot(offset[..., 0], offset[..., 1])
        turn = np.arctan2(offset[..., 1], offset[..., 0]) - self._angle
        turn = np.abs((turn + math.pi) % (2 * math.pi) - math.pi)
        return ((turn < self._half * 0.95) & (readings[None] > far + THROUGH_M)).sum(axis=1)


class GoAround:
    """Chooses where on the road to drive. `active` while something stands on the road."""

    def __init__(
        self, config: GoAroundConfig, ring: DistanceRingConfig, car: CarConfig, road_width_m: float
    ) -> None:
        self._c, self._ring, self._car = config, ring, car
        self._half_road = road_width_m / 2
        self._map = ObstacleMap(ring)
        self._points: np.ndarray | None = None
        most = self._half_road - ring.half_width_m  # then the body is at the edge of the road
        self._choices = np.linspace(-most, most, 2 * round(most / CHOICE_M) + 1)
        self.left_m: float | None = None  # where the car wants to be beside the middle
        self._stood_steps = 0  # although it wanted to drive
        self._to_back_up_m = 0.0  # still to drive backwards
        self._tries = 1
        self._wants_to_drive = False
        self.active = False
        self.blocked = False  # stands still, because there is not enough room

    def moved(self, forward_m: float, left_m: float, turned_rad: float) -> None:
        self._map.moved(forward_m, left_m, turned_rad)
        stands = abs(forward_m) < STANDS_M
        self._stood_steps = self._stood_steps + 1 if stands and self._wants_to_drive else 0
        self._to_back_up_m = max(self._to_back_up_m + min(forward_m, 0.0), 0.0)

    def command(self, points: np.ndarray, readings: np.ndarray, normal: Command) -> Command:
        """`points`: the middle of the road. `normal`: what the driving network wants."""
        c = self._c
        share = c.filter_share if self._points is not None and self.active else 1.0
        self._points = points if share == 1.0 else share * points + (1 - share) * self._points
        road = RoadMap(self._points)
        places = self._map.look(readings)
        along, aside = road.locate(places) if len(places) else (np.zeros(0), np.zeros(0))
        on_road = np.abs(aside) < self._half_road + c.beside_road_m
        ahead = on_road & (along > -c.behind_m) & (along < c.look_m)
        here = -float(road.locate(np.zeros((1, 2)))[1][0])  # the middle, seen from the car
        if not ahead.any():
            self.left_m, self.blocked = None, False
            self._tries, self._to_back_up_m, self._wants_to_drive = 1, 0.0, False
            if not self.active or abs(here) < c.back_m:
                self.active = False
                return normal
            return Command(self._steer(road, 0.0), min(normal.speed, c.slow_mps))
        self.active = True
        first = float(along[ahead].min())
        self.left_m, space = self._best_place(aside[ahead & (along < max(first, 0) + c.together_m)])
        self.blocked = space < c.least_clear_m and first > 0.0
        speed = min(normal.speed, c.slow_mps)
        if self.blocked and first < c.wait_m:
            speed = 0.0
        self._wants_to_drive = speed > 0.0
        if self._stood_steps >= c.stuck_s * self._car.control_rate_hz:
            self._stood_steps = 0
            if self._to_back_up_m > 0.0:
                self._to_back_up_m = 0.0  # no room behind the car either
            elif self._tries < c.tries:
                self._tries += 1
                self._to_back_up_m = c.back_up_m
        if self._to_back_up_m > 0.0:
            return Command(self._straighten(road), -c.back_up_mps)
        return Command(self._steer(road, self.left_m), speed)

    def _straighten(self, road: RoadMap) -> float:
        """Steering that makes a car parallel to the road while it drives backwards."""
        return min(max(-2.0 * road.heading_rad / self._car.max_steer_rad, -1.0), 1.0)

    def _best_place(self, aside: np.ndarray) -> tuple[float, float]:
        """Where across the road to drive, and the free space there. `aside`: what is in the way."""
        c, places = self._c, self._choices
        # An obstacle between two seen places is no gap, so only the space to the next one counts
        space = np.abs(places[:, None] - aside).min(axis=1) - self._ring.half_width_m
        edge = places[-1] - np.abs(places)
        cost = np.maximum(c.clear_m - space, 0.0) + np.maximum(c.edge_m - edge, 0.0)
        cost += c.middle_cost * np.abs(places)
        if self.left_m is not None:
            cost += c.change_cost * np.abs(places - self.left_m)
        best = int(cost.argmin())
        return float(places[best]), float(min(space[best], space.max()))

    def _steer(self, road: RoadMap, left_m: float) -> float:
        """Pure pursuit to a place on the road, `left_m` beside its middle."""
        start = float(road.locate(np.zeros((1, 2)))[0][0])
        forward, left = road.place(start + self._c.lookahead_m, left_m)
        angle = math.atan2(
            2 * self._car.wheelbase_m * math.sin(math.atan2(left, forward)),
            math.hypot(forward, left),
        )
        return min(max(angle / self._car.max_steer_rad, -1.0), 1.0)
