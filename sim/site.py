"""A parking lot next to a track, and the blue line that leads from the road to it.

The line leaves the road where the car would if it drove straight on. It ends in a bar across the
lane of the lot. From the bar, the car knows where the wanted space is, because it was told.
"""

import math
from dataclasses import dataclass, replace

import cv2
import numpy as np

from car.config import TrackConfig
from sim.parking import Box, Lot
from sim.texture import world_to_texture
from sim.track import Track

BLUE = (30, 90, 220)
LINE_WIDTH_M = 0.05
BAR_LENGTH_M = 0.40
BAR_AHEAD_M = 0.32  # the bar is this far ahead of the rear axle when the car should stop
CLEAR_OF_ROAD_M = 0.30  # between the edge of the road and the lot
SPACE_LINE_M = 0.02
TRY_EVERY_M = 0.15
LINE_LENGTHS_M = np.arange(1.5, 6.0, 0.1)
WORLD_M = 18.0  # the lot may lie outside the square in which tracks are made

Pose = tuple[float, float, float]


@dataclass(frozen=True)
class Site:
    track: Track
    direction: int
    lot: Lot
    origin: Pose  # of the lot's frame in the world
    exit_m: float  # progress on the track where the line points straight ahead
    line: np.ndarray  # its start and its end, the middle of the bar, in the world

    def to_world(self, x: float, y: float, heading: float = 0.0) -> Pose:
        ox, oy, turn = self.origin
        cos, sin = math.cos(turn), math.sin(turn)
        return ox + x * cos - y * sin, oy + x * sin + y * cos, turn + heading

    def to_lot(self, x: float, y: float, heading: float) -> Pose:
        ox, oy, turn = self.origin
        cos, sin = math.cos(turn), math.sin(turn)
        dx, dy = x - ox, y - oy
        turned = math.remainder(heading - turn, 2 * math.pi)
        return dx * cos + dy * sin, dy * cos - dx * sin, turned

    def box_in_world(self, box: Box) -> Box:
        x, y, heading = self.to_world(box.x_m, box.y_m, box.heading_rad)
        return replace(box, x_m=x, y_m=y, heading_rad=heading)


def bar_in_lot_m(lot: Lot) -> float:
    """Where the bar crosses the lane. The car stops before it, where its drives always began."""
    return lot.start[0] + BAR_AHEAD_M


def place_lot(track: Track, direction: int, lot: Lot) -> Site | None:
    """Put the lot where the line can be shortest. None if it fits nowhere."""
    half_road = track.road_width_m / 2
    corners = np.concatenate([_corners(b) for b in lot.spaces])
    corners = np.concatenate([corners, (corners + np.roll(corners, 1, axis=0)) / 2])
    bar_x = bar_in_lot_m(lot)
    middle = track.centerline
    for length in LINE_LENGTHS_M:
        for progress in np.arange(0.0, track.length_m, TRY_EVERY_M):
            x, y, heading = track.pose_at(progress)
            heading += math.pi if direction == -1 else 0.0
            ahead = np.array([math.cos(heading), math.sin(heading)])
            aside = np.array([-ahead[1], ahead[0]])
            line = np.array([x, y]) + np.arange(0.0, length + 0.05, 0.05)[:, None] * ahead
            off = _distance(line, middle)
            out = np.flatnonzero(off > half_road)
            # Once it has left the road, it must not come near it again
            if not len(out) or (np.diff(off[out[0] :]) < 0).any():
                continue
            origin = np.array([x, y]) + (length - bar_x) * ahead
            places = origin + corners[:, :1] * ahead + corners[:, 1:] * aside
            if _distance(places, middle).min() < half_road + CLEAR_OF_ROAD_M:
                continue
            if np.abs(places).max() > WORLD_M / 2:
                continue
            return Site(
                track,
                direction,
                lot,
                (float(origin[0]), float(origin[1]), heading),
                float(progress),
                np.array([line[out[0]], [x, y] + length * ahead]),
            )
    return None


def _distance(places: np.ndarray, middle: np.ndarray) -> np.ndarray:
    return np.linalg.norm(places[:, None] - middle[None, ::4], axis=2).min(axis=1)


def _corners(box: Box) -> np.ndarray:
    cos, sin = math.cos(box.heading_rad), math.sin(box.heading_rad)
    ends = np.array([(1, 1), (1, -1), (-1, -1), (-1, 1)]) * (box.half_length_m, box.half_width_m)
    turned = ends @ np.array([[cos, sin], [-sin, cos]])
    return turned + (box.x_m, box.y_m)


def paint(texture: np.ndarray, site: Site, config: TrackConfig) -> None:
    """Draw the blue line, its bar and the white lines of the spaces on the floor."""

    def fill(corners: np.ndarray, colour: tuple[int, int, int]) -> None:
        points = np.round(world_to_texture(corners, config) * 16).astype(np.int32)
        cv2.fillPoly(texture, [points], colour, lineType=cv2.LINE_AA, shift=4)

    for space in site.lot.spaces:
        corners = _corners(site.box_in_world(space))
        for a, b in zip(corners, np.roll(corners, -1, axis=0), strict=True):
            fill(_strip(a, b, SPACE_LINE_M), config.line_rgb)
    start, end = site.line
    fill(_strip(start, end, LINE_WIDTH_M), BLUE)
    ahead = (end - start) / np.linalg.norm(end - start)
    aside = np.array([-ahead[1], ahead[0]]) * BAR_LENGTH_M / 2
    fill(_strip(end - aside, end + aside, LINE_WIDTH_M), BLUE)


def _strip(start: np.ndarray, end: np.ndarray, width_m: float) -> np.ndarray:
    ahead = (end - start) / np.linalg.norm(end - start)
    aside = np.array([-ahead[1], ahead[0]]) * width_m / 2
    return np.array([start + aside, end + aside, end - aside, start - aside])
