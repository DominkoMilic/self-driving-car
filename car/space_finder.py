"""Finds the wanted space exactly while the car drives, from the cars parked beside it.

Somebody tells the car roughly where the space is and how large it is. That can be centimetres off,
too much for a tight space. The distance sensors cannot see the painted lines, but they see the cars
parked along the row, and all spaces of a row have the same size.

Seen along the row of spaces, the car looks at a line through all of them. Every reading says: in
this slice nothing is nearer than this. So a part of the line is free, and after some readings the
gap between the two nearest parked cars stands out. Their distance from the lane tells how deep the
space is, and whether the whole row is turned.

It works on many cars at once, like car/parking_guard.py.
"""

import math
from dataclasses import dataclass

import numpy as np

from car.config import DistanceRingConfig, SpaceFinderConfig
from car.surround import ring_zones, slice_rad

CORNER_M = 0.03  # so far beside its corner a slanted car is still about as near to the lane
LINE_BEHIND_M = 0.05  # the line goes through the parked cars, so far behind their nearest corner
SPACES = 4  # parked cars are used up to this many spaces away


@dataclass(frozen=True)
class WantedSpaces:
    """What the cars were told. One row per car, in the frame in which they know their own place."""

    middle: np.ndarray  # x, y
    lane_rad: np.ndarray  # direction of the lane
    slant_rad: np.ndarray  # direction of the space, seen from the lane
    side: np.ndarray  # 1: on the left of the lane, -1: on the right
    pitch_m: np.ndarray  # from one space to the next along the lane
    beside: np.ndarray  # whether cars park sideways here


class SpaceFinder:
    def __init__(
        self, told: WantedSpaces, config: SpaceFinderConfig, ring: DistanceRingConfig
    ) -> None:
        self._told, self._config = told, config
        zones = ring_zones(ring)
        self._sensors = np.array([(z.forward_m, z.left_m) for z in zones])
        self._angles = np.array([z.angle_rad for z in zones])
        self._half = slice_rad(ring) / 2
        self._range_m = min(config.range_m, ring.max_range_m)  # this reading means: nothing seen
        long, wide = ring.half_length_m, ring.half_width_m  # parked cars are like this one
        sin, cos = np.abs(np.sin(told.slant_rad)), np.abs(np.cos(told.slant_rad))
        # How far a parked car reaches from the middle of its space towards the lane
        self._near_end = np.where(told.beside, wide, long * sin + wide * cos)
        # Into the space, seen from the lane: x along the lane, y away from it
        self._inwards = np.stack([np.where(told.beside, 0.0, cos * _slope(told)), sin], axis=1)
        self._inwards[told.beside] = 0.0, 1.0
        # Where along the lane a parked car comes nearest to it, seen from the middle of its space.
        # A slanted car does so with one corner, the others with a whole side
        into = self._inwards[:, 0]
        self._corner = np.where(told.beside, 0.0, wide * sin * np.sign(into) - long * into)
        self._corner = np.where(np.abs(into) < 0.05, 0.0, self._corner)
        self._corner_width = np.where(
            told.beside, long, np.where(np.abs(into) < 0.05, wide, CORNER_M)
        )
        self._line = LINE_BEHIND_M - self._near_end  # how deep it is, from the middle of the space
        # The corners of a parked car, seen from the middle of its space: along the lane, and deep
        ahead = self._inwards * long
        aside = self._inwards[:, ::-1] * np.array([1.0, -1.0]) * wide
        ahead[told.beside], aside[told.beside] = (long, 0.0), (0.0, wide)
        self._outline = np.stack(
            [ahead + aside, ahead - aside, -ahead - aside, aside - ahead], axis=1
        )
        count = len(told.side)
        self._cells = round(2 * config.reach_m / config.cell_m) + 1
        self._free = np.zeros((count, self._cells))
        self._looks = np.zeros((count, self._cells))
        self._taken = np.zeros((count, self._cells))
        self._depths = np.zeros((count, 2 * SPACES + 1, 2))  # of every space: number, sum

    def look(
        self,
        readings: np.ndarray,
        x: np.ndarray,
        y: np.ndarray,
        heading: np.ndarray,
        which: np.ndarray,
    ) -> None:
        """New readings from where the cars are, noisy but not delayed. Only `which` cars look."""
        told = self._told
        cos, sin = np.cos(heading)[:, None], np.sin(heading)[:, None]
        sx, sy = self._sensors.T
        dx = x[:, None] + sx * cos - sy * sin - told.middle[:, :1]
        dy = y[:, None] + sx * sin + sy * cos - told.middle[:, 1:]
        cos, sin = np.cos(told.lane_rad)[:, None], np.sin(told.lane_rad)[:, None]
        side = told.side[:, None]
        along, deep = dx * cos + dy * sin, (-dx * sin + dy * cos) * side
        angle = ((self._angles + heading[:, None]) - told.lane_rad[:, None]) * side
        deep = np.where(which[:, None], deep, 1e3)  # as if beyond the space, where nothing counts
        self._look_along_the_line(readings, along, deep, angle)
        self._look_at_the_neighbours(readings, along, deep, angle)

    def _look_along_the_line(
        self, readings: np.ndarray, along: np.ndarray, deep: np.ndarray, angle: np.ndarray
    ) -> None:
        c = self._config
        height = self._line[:, None] - deep
        first, last = np.sin(angle - self._half), np.sin(angle + self._half)
        hits = (height > 0.01) & (first > 0.05) & (last > 0.05)
        cars, zones = np.nonzero(hits)
        height, place, angle = height[hits], along[hits], angle[hits]
        high = place + height / np.tan(angle - self._half)
        low = place + height / np.tan(angle + self._half)
        sure = readings[cars, zones] - c.certain_m
        across = np.sqrt(np.maximum(sure**2 - height**2, 0.0))
        self._count(self._looks, cars, low, high)
        free_low, free_high = np.maximum(low, place - across), np.minimum(high, place + across)
        seen = sure > height
        self._count(self._free, cars[seen], free_low[seen], free_high[seen])
        # Something was seen at this distance: outside the circle of what is free, on both sides
        reading = readings[cars, zones]
        outer = np.sqrt(np.maximum((reading + c.taken_within_m) ** 2 - height**2, 0.0))
        seen = reading < self._range_m
        for start, end in ((place - outer, place - across), (place + across, place + outer)):
            start, end = np.maximum(low, start), np.minimum(high, end)
            self._count(self._taken, cars[seen], start[seen], end[seen])

    def _count(
        self, votes: np.ndarray, cars: np.ndarray, low: np.ndarray, high: np.ndarray
    ) -> None:
        """One more vote for every cell between `low` and `high`."""
        c = self._config
        first = np.clip(np.ceil((low + c.reach_m) / c.cell_m), 0, self._cells).astype(int)
        after = np.clip(np.floor((high + c.reach_m) / c.cell_m) + 1, 0, self._cells).astype(int)
        some = after > first
        change = np.zeros((len(votes), self._cells + 1))
        np.add.at(change, (cars[some], first[some]), 1)
        np.add.at(change, (cars[some], after[some]), -1)
        votes += np.cumsum(change, axis=1)[:, :-1]

    def _look_at_the_neighbours(
        self, readings: np.ndarray, along: np.ndarray, deep: np.ndarray, angle: np.ndarray
    ) -> None:
        """A slice that looks straight away from the lane measures the depth directly."""
        straight = np.abs(np.remainder(angle - math.pi / 2 + math.pi, 2 * math.pi) - math.pi)
        depth = deep + readings + self._near_end[:, None]
        seen = (straight < self._half) & (np.abs(depth) < self._config.most_wrong_m)
        seen &= readings < self._range_m
        pitch = self._told.pitch_m[:, None]
        along = along - self._corner[:, None]
        space = np.round(along / pitch)
        seen &= (space != 0) & (np.abs(space) <= SPACES)
        seen &= np.abs(along - space * pitch) < self._corner_width[:, None]
        cars, _ = np.nonzero(seen)
        values = np.stack([np.ones(len(cars)), depth[seen]], axis=1)
        np.add.at(self._depths, (cars, space[seen].astype(int) + SPACES), values)

    def gap(self) -> tuple[np.ndarray, np.ndarray]:
        """Both ends of the free part of the line, from the middle that was told. NaN: not seen."""
        c = self._config
        free = (self._free >= c.free_looks) & (self._free > c.free_share * self._looks)
        middle = self._cells // 2
        near = round(0.05 / c.cell_m)
        cells = np.arange(self._cells)
        # The free cell that is nearest to the middle
        cost = np.where(free, np.abs(cells - middle), self._cells)
        start = cost.argmin(axis=1)
        known = cost.min(axis=1) <= near
        closed = ~free
        before = np.where(closed & (cells < start[:, None]), cells, -1).max(axis=1)
        after = np.where(closed & (cells > start[:, None]), cells, self._cells).min(axis=1)
        low = (before + 0.5) * c.cell_m - c.reach_m
        high = (after - 0.5) * c.cell_m - c.reach_m
        low = np.where(known & (before >= 0) & self._is_taken(before, -1), low, np.nan)
        high = np.where(known & (after < self._cells) & self._is_taken(after, 1), high, np.nan)
        return low, high

    def _is_taken(self, cell: np.ndarray, way: int) -> np.ndarray:
        """Whether something was really seen there. Maybe the view was only blocked."""
        rows = np.arange(len(cell))
        few = [np.clip(cell + way * k, 0, self._cells - 1) for k in range(5)]
        taken = np.max([self._taken[rows, one] for one in few], axis=0)
        looks = np.max([self._looks[rows, one] for one in few], axis=0)
        return (taken >= self._config.free_looks) & (taken > self._config.free_share * looks)

    def _empty(self) -> np.ndarray:
        """Spaces that the car has looked through. What it measured there is no parked car."""
        c = self._config
        spaces = np.arange(-SPACES, SPACES + 1) * self._told.pitch_m[:, None]
        cells = np.round((spaces + self._corner[:, None] + c.reach_m) / c.cell_m).astype(int)
        inside = (cells >= 0) & (cells < self._cells)
        cells = np.clip(cells, 0, self._cells - 1)
        free, looks = (np.take_along_axis(v, cells, axis=1) for v in (self._free, self._looks))
        return inside & (free >= c.free_looks) & (free > c.empty_share * looks)

    def found(self, told_goal: np.ndarray, rear_axle_m: float) -> np.ndarray:
        """The corrected goal of the rear axle: x, y and heading.

        `rear_axle_m` is how far it is behind the middle of the car, which ends in the middle of the
        space.
        """
        change = self.correction()
        heading = told_goal[:, 2] + change[:, 2]
        middle = self._told.middle + change[:, :2]
        back = rear_axle_m * np.stack([np.cos(heading), np.sin(heading)], axis=1)
        return np.column_stack([middle - back, heading])

    def correction(self) -> np.ndarray:
        """What to add to the told middle of the space, and to its direction: x, y and turn."""
        told, c = self._told, self._config
        sure, neighbour_sure = c.told_m**-2, c.neighbour_m**-2

        # Depth and turn: a straight line through the ends of all parked cars that were seen
        seen = self._seen()
        depth = np.where(seen, self._depths[..., 1] / np.maximum(self._depths[..., 0], 1), 0.0)
        place = np.arange(-SPACES, SPACES + 1) * told.pitch_m[:, None] + self._corner[:, None]
        w = seen * neighbour_sure
        a, b = sure + w.sum(axis=1), (w * place).sum(axis=1)
        d = c.told_turn_rad**-2 + (w * place**2).sum(axis=1)
        p, q = (w * depth).sum(axis=1), (w * depth * place).sum(axis=1)
        deep, turn = (d * p - b * q) / (a * d - b * b), (a * q - b * p) / (a * d - b * b)

        # Along the lane: the gap ends where a parked car begins, a whole number of spaces away
        begins, ends = self._on_the_line(deep)
        wrong = []
        for end, way, edge in zip(self.gap(), (-1, 1), (ends, begins), strict=True):
            spaces = np.maximum(np.round(way * (end - edge) / told.pitch_m), 1)
            wrong.append(end + way * c.end_missed_m - (way * spaces * told.pitch_m + edge))
        wrong = np.array(wrong)
        good = np.abs(wrong) <= c.most_wrong_m  # also false for NaN
        slanted = np.abs(self._inwards[:, 0]) > 0.05
        end_sure = np.where(slanted, c.slanted_m, c.neighbour_m) ** -2.0
        total = np.where(good, wrong, 0.0).sum(axis=0) * end_sure
        weight = sure + good.sum(axis=0) * end_sure
        along = total / weight

        cos, sin = np.cos(told.lane_rad), np.sin(told.lane_rad)
        deep, turn = deep * told.side, turn * told.side
        return np.stack([along * cos - deep * sin, along * sin + deep * cos, turn], axis=1)

    def _seen(self) -> np.ndarray:
        """In which spaces of the row a parked car was measured."""
        return (self._depths[..., 0] >= self._config.free_looks) & ~self._empty()

    def measured(self) -> np.ndarray:
        """How many parked cars the depth comes from. With few, the space may be somewhere else."""
        return self._seen().sum(axis=1)

    def _on_the_line(self, deep: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Where a parked car begins and ends on the line, seen from the middle of its space.

        `deep`: how much deeper than told the spaces are. So the line is nearer to their ends.
        """
        line = self._line - deep
        begins, ends = np.full(len(line), np.inf), np.full(len(line), -np.inf)
        for k in range(4):
            x, y = self._outline[:, k].T
            other_x, other_y = self._outline[:, (k + 1) % 4].T
            crosses = (y - line) * (other_y - line) < 0
            share = (line - y) / np.where(crosses, other_y - y, 1.0)
            place = x + share * (other_x - x)
            begins = np.where(crosses, np.minimum(begins, place), begins)
            ends = np.where(crosses, np.maximum(ends, place), ends)
        return begins, ends


def _slope(told: WantedSpaces) -> np.ndarray:
    """1 if a slanted space leads forwards along the lane, seen from the lane, and -1 if back."""
    return np.sign(np.cos(told.slant_rad) * np.sin(told.slant_rad) * told.side)
