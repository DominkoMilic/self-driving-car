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
from car.road import SPACING_M, RoadMap
from car.surround import PLACES_PER_SLICE, ring_zones, slice_rad

CELL_M = 0.02  # two places in the same square of this size count as one
AGE_STEPS = 12  # a place where nothing was seen for so long is forgotten
LOOKS_THROUGH = 2  # a place is empty when this many looks went through it
SPACE_SHARE = 0.2
PATH_STEPS = 6
LOOKS_AGAIN = 2  # times that a waiting car drives back to see if there is room after all
NEAR_POINTS = 4  # of the road, which the camera sees best
NEAREST_LOOK_M = 0.3
FITS_M = 0.01
MUCH_BETTER = 0.5  # the cost of the other side is lower by this
OTHER_SIDE = 100.0  # cost that is higher than all others
BACK_TO_MIDDLE = 1.5  # radians of slant for each metre beside the middle
BACK_TURNS = 1.5  # of the wheels, for each radian that the car has to turn
LEAST_SLOPE = 0.05
WAY_STEPS = 200
BESIDE_ITS_WAY_M = 0.03
STANDS_M = 0.001  # driving less than this in a step is standing
PART_OF_SLICE = 0.5
CHOICE_M = 0.01  # between two places across the road that are compared
THROUGH_M = 0.04  # a look ends this far behind a place to count as through it


def seen_after(
    places: np.ndarray, forward_m: float, left_m: float, turned_rad: float
) -> np.ndarray:
    """The same places, seen from the car after it has moved."""
    cos, sin = math.cos(turned_rad), math.sin(turned_rad)
    x, y = places[:, 0] - forward_m, places[:, 1] - left_m
    return np.stack([x * cos + y * sin, y * cos - x * sin], axis=1)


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
        # Something that fills only the edge of a slice would look too wide with the whole arc.
        # The guard always counts the whole arc.
        across = np.linspace(-self._half, self._half, PLACES_PER_SLICE) * PART_OF_SLICE
        angles = self._angle[:, None] + across
        self._fan = np.stack([np.cos(angles), np.sin(angles)], axis=-1)
        self.places = np.zeros((0, 2))  # forward and left of the rear axle
        self._age = np.zeros(0, dtype=int)
        self._through = np.zeros(0, dtype=int)

    def moved(self, forward_m: float, left_m: float, turned_rad: float) -> None:
        self.places = seen_after(self.places, forward_m, left_m, turned_rad)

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
        self._widest_m = self._half_road - ring.half_width_m  # the body is at the edge
        most = self._widest_m - config.nearest_edge_m
        self._choices = np.linspace(-most, most, 2 * round(most / CHOICE_M) + 1)
        self.left_m: float | None = None  # where the car wants to be beside the middle
        self.first_m = math.inf  # along the road to the nearest obstacle on it
        self._path_m = 0.0  # the same for now, on its gentle way there
        self._driven_m = 0.0  # in the last step
        self._way = np.zeros((0, 2))  # where the rear axle has been, as seen from the car
        self._cost: np.ndarray | None = None  # of every place, averaged over time
        self._looks, self._wrong_side = 0.0, False
        self._nose_to_edge_m = config.nose_to_edge_m
        self._space_m: float | None = None  # beside the body there, averaged over time
        self._stood_steps = 0  # although it wanted to drive
        self._to_back_up_m = 0.0  # still to drive backwards
        self._tries = 1
        self._wants_to_drive = False
        self.active = False
        self.blocked = False  # stands still, because there is not enough room

    def moved(self, forward_m: float, left_m: float, turned_rad: float) -> None:
        self._map.moved(forward_m, left_m, turned_rad)
        if self._points is not None:
            self._points = seen_after(self._points, forward_m, left_m, turned_rad)
        self._driven_m = forward_m
        self._way = seen_after(self._way, forward_m, left_m, turned_rad)
        if forward_m > 0.0:
            self._way = np.vstack([self._way[-WAY_STEPS:], [0.0, 0.0]])
        stands = abs(forward_m) < STANDS_M
        self._stood_steps = self._stood_steps + 1 if stands and self._wants_to_drive else 0
        self._to_back_up_m = max(self._to_back_up_m + min(forward_m, 0.0), 0.0)

    def command(
        self, points: np.ndarray, readings: np.ndarray, normal: Command, allowed: bool = True
    ) -> Command:
        """`points`: the middle of the road. `normal`: what the driving network wants.

        `allowed`: whether the safety layer would let the car drive like `normal`.
        """
        c = self._c
        if self._points is not None:  # the average with the older images, as seen from here
            old = RoadMap(self._points)
            start = float(old.locate(np.zeros((1, 2)))[0][0])
            old = np.array([old.place(start + i * SPACING_M, 0.0) for i in range(len(points))])
            # A near obstacle hides the lines. There the car relies on how it has moved since.
            hidden = self.active and self.first_m < c.hides_m
            share = c.hidden_share if hidden else c.filter_share
            # A road does not jump. An image that says so is probably wrong and counts little.
            off = float(np.abs(points - old)[:NEAR_POINTS].max())
            share *= min(c.jump_m / max(off, 1e-6), 1.0) ** 2
            points = share * points + (1 - share) * old
        self._points = points
        road = RoadMap(points)
        places = self._map.look(readings)
        along, aside = road.locate(places) if len(places) else (np.zeros(0), np.zeros(0))
        on_road = np.abs(aside) < self._half_road + c.beside_road_m
        ahead = on_road & (along > -c.behind_m) & (along < c.look_m)
        here = float(road.locate(np.zeros((1, 2)))[1][0])  # left of the middle
        if not ahead.any():
            self.left_m, self.blocked, self._space_m = None, False, None
            self.first_m, self._cost = math.inf, None
            self._tries, self._to_back_up_m, self._wants_to_drive = 1, 0.0, False
            back = abs(here) < c.back_m and abs(road.heading_rad) < c.back_rad
            lost = abs(here) > c.lost_m  # the driving network does not find back by itself
            # In a bend, something beside the road can be too near for the speed of the network
            needed = lost or not allowed
            if not needed and (back or not self.active):
                self.active = False
                return normal
            if not self.active:
                self.active, self._path_m = True, here
            return Command(self._steer(road, 0.0, c.look_m), min(normal.speed, c.slow_mps))
        if not self.active:
            self._path_m = here
        self.active = True
        first = self.first_m = float(along[ahead].min())
        in_the_way = aside[ahead & (along < max(first, 0) + c.together_m)]
        self.left_m, space = self._best_place(in_the_way, first, road.bend_per_m)
        if self._space_m is None or self._to_back_up_m > 0.0:
            self._space_m = space
        self._space_m += SPACE_SHARE * (space - self._space_m)
        self.blocked = self._space_m < c.least_clear_m and first > 0.0
        part = min(max(self._space_m / c.clear_m, 0.0), 1.0)
        self._nose_to_edge_m = c.nose_to_edge_m + part * c.nose_more_m  # gently if there is room
        speed = min(normal.speed, c.narrow_mps + part * (c.slow_mps - c.narrow_mps))
        if self.blocked and first < c.wait_m:
            speed = 0.0
        again = self._tries <= LOOKS_AGAIN or self._wrong_side
        waits = self.blocked and first < c.wait_m and again
        self._wants_to_drive = speed > 0.0 or waits  # waiting, it drives back to look again
        stuck = self._stood_steps >= c.stuck_s * self._car.control_rate_hz
        if stuck and self._to_back_up_m > 0.0:
            self._to_back_up_m = 0.0  # no room behind the car either
            self._stood_steps = 0
        beside_it = c.in_line_from_m < first < c.in_line_until_m
        # Not where it wants to be, and there it does not fit either
        missed = beside_it and not self.blocked and abs(here - self.left_m) > c.in_line_m
        there = self._spaces(np.array([here]), in_the_way, road.bend_per_m)
        missed = missed and min(there[0][0], there[1][0]) < FITS_M
        if (stuck or missed) and self._to_back_up_m == 0.0:
            self._stood_steps = 0
            if self._tries < c.tries:
                self._tries += 1
                self._to_back_up_m = c.back_up_m
            elif missed:
                speed = 0.0
        if abs(here) > self._widest_m + c.back_out_m or self._beside_its_way(here):
            self._to_back_up_m = 0.0  # it must not leave the road backwards
        if self._to_back_up_m > 0.0:
            self._path_m, self.left_m = here, None  # it may also take the other side now
            return Command(self._steer_back(road, here), -c.back_up_mps)
        return Command(self._steer(road, self.left_m, first - c.in_line_until_m), speed)

    def _beside_its_way(self, here: float) -> bool:
        """Whether the car is farther outside than when it came along here.

        The image can be wrong about where the road is. The wheels know where the car came from.
        """
        if not len(self._way):
            return False
        came_by = self._way[np.hypot(*self._way.T).argmin()]
        outside = -came_by[1] * math.copysign(1.0, here)
        return outside > BESIDE_ITS_WAY_M

    def _steer_back(self, road: RoadMap, here: float) -> float:
        """Steering backwards, to the middle of the road and then parallel to it."""
        # Backwards, a car comes to the right when its nose points to the left
        nose_m = self._ring.center_forward_m + self._ring.half_length_m
        most = max((self._widest_m - self._c.nose_to_edge_m - abs(here)) / nose_m, 0.0)
        wanted = min(max(BACK_TO_MIDDLE * here, -most), most)
        turn = wanted + road.heading_rad  # still to turn, to the left
        along_the_bend = math.atan(self._car.wheelbase_m * road.bend_per_m)
        angle = along_the_bend - BACK_TURNS * turn
        return min(max(angle / self._car.max_steer_rad, -1.0), 1.0)

    def _spaces(
        self, places: np.ndarray, aside: np.ndarray, bend_per_m: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Beside a car in these places: free to the next obstacle, and to the edge of the road."""
        # In a bend, the nose is farther outside than the rear axle, by up to 4 cm
        nose_m = self._ring.center_forward_m + self._ring.half_length_m
        nose = places - nose_m**2 * bend_per_m / 2
        space = np.minimum(
            np.abs(places[:, None] - aside).min(axis=1), np.abs(nose[:, None] - aside).min(axis=1)
        )
        edge = self._widest_m - np.maximum(np.abs(places), np.abs(nose))
        return space - self._ring.half_width_m, edge

    def _best_place(
        self, aside: np.ndarray, first_m: float, bend_per_m: float
    ) -> tuple[float, float]:
        """Where across the road to drive, and the free space there.

        `aside`: what is in the way. `first_m`: how far it is. Near it, it is too late to take the
        other side.
        """
        c, places = self._c, self._choices
        self._wrong_side = False
        # An obstacle between two seen places is no gap, so only the space to the next one counts
        space, edge = self._spaces(places, aside, bend_per_m)
        # Squares, so that in a narrow gap both sides get the same
        cost = (np.maximum(c.clear_m - space, 0.0) / c.clear_m) ** 2
        cost += (np.maximum(c.edge_m - edge, 0.0) / c.edge_m) ** 2
        cost += c.middle_cost * np.abs(places)
        if self._cost is not None:  # one noisy look should not change the plan
            # Seen from nearby, it is clearer how wide something is. So a near look counts more,
            # and the car still knows it after it has backed up.
            weight = 1 / max(first_m, NEAREST_LOOK_M) ** 2
            self._looks = c.cost_memory * self._looks + weight
            cost = self._cost + weight / self._looks * (cost - self._cost)
        else:
            self._looks = 0.0
        self._cost = cost
        cost = cost.copy()
        if self.left_m is not None:
            cost += c.change_cost * np.abs(places - self.left_m)
            if first_m < c.decided_m:
                beyond = ((aside - self.left_m) * (aside - places[:, None]) < 0).any(axis=1)
                if beyond.any() and not beyond.all():
                    better = cost[~beyond].min() - cost[beyond].min()
                    self._wrong_side = better > MUCH_BETTER
                cost += OTHER_SIDE * beyond
        best = int(cost.argmin())
        return float(places[best]), float(min(space[best], space.max()))

    def _steer(self, road: RoadMap, left_m: float, within_m: float) -> float:
        """Pure pursuit on a path that leads to `left_m` beside the middle of the road.

        As gently as possible, but it should be there after `within_m`.
        """
        c = self._c
        slope = abs(left_m - self._path_m) / max(within_m, 0.05)
        slope = min(max(slope, c.aside_per_m), c.most_aside_per_m)
        self._path_m = self._along_path(self._path_m, left_m, slope, max(self._driven_m, 0.0))
        there = self._path_m
        for _ in range(PATH_STEPS):
            there = self._along_path(there, left_m, slope, c.lookahead_m / PATH_STEPS)
        start = float(road.locate(np.zeros((1, 2)))[0][0])
        forward, left = road.place(start + c.lookahead_m, there)
        angle = math.atan2(
            2 * self._car.wheelbase_m * math.sin(math.atan2(left, forward)),
            math.hypot(forward, left),
        )
        return min(max(angle / self._car.max_steer_rad, -1.0), 1.0)

    def _along_path(self, from_m: float, to_m: float, slope: float, driven_m: float) -> float:
        """Where the path is after `driven_m`, beside the middle of the road."""
        way = 1.0 if to_m > from_m else -1.0
        # On a slanted path, the nose is farther out than the rear axle
        nose_m = self._ring.center_forward_m + self._ring.half_length_m
        most = (self._widest_m - self._nose_to_edge_m - way * from_m) / nose_m
        slope = max(min(slope, most), LEAST_SLOPE)
        return from_m + way * min(slope * driven_m, abs(to_m - from_m))
