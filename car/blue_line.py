"""Following the blue line that leads from the road to the parking lot.

The line ends in a bar across the lane. The car stops right before it, and then knows where it
stands: how far before the bar, how far beside the line, and how much it is turned.

Nothing here is learned. Blue is the only colour on the floor, so the pixels that are bluer than
the rest are the line, and the geometry of the camera says where on the floor they are. A blue
thing that stands on the floor is no line. The distance sensors see things, but no paint.
"""

import math
from dataclasses import dataclass

import cv2
import numpy as np

from car.camera_geometry import floor_points
from car.config import BlueLineConfig, CameraConfig, CarConfig
from car.interfaces import Command

SLICES = 240  # directions around the camera, 1.5 degrees each
HIDES_SLICES = 3  # something is at least so much wider than the place where it was seen
BEFORE_A_THING = 0.65  # a crooked camera sees things that far away as near as this part of it
SENSORS_SEE_M = 2.0  # there may be something farther away than this
LOST_IMAGES = 10  # so many images in a row without the line, then it was none


@dataclass(frozen=True)
class BarPose:
    """The middle of the bar, and the direction of the line, seen from the car."""

    forward_m: float
    left_m: float
    turned_rad: float


class BlueLine:
    def __init__(self, config: BlueLineConfig, camera: CameraConfig, car: CarConfig) -> None:
        self._c, self._car, self._camera = config, car, camera
        rows = np.arange(camera.crop_top_row, camera.crop_end_row)
        floor, above = floor_points(camera, rows.astype(float))
        near = ~above[:, None] & (floor[..., 0] < config.look_m)
        self._rows = slice(camera.crop_top_row, camera.crop_end_row)
        self._floor, self._near = floor, near
        self._seen = self._lost = 0  # images in a row with and without a line
        self.active = False
        self.arrived = False
        self.place: np.ndarray | None = None  # a point on the line, seen from the car
        self.turned_rad = 0.0  # direction of the line
        self.bar_m: float | None = None  # from that point along the line to the bar

    def moved(self, forward_m: float, left_m: float, turned_rad: float) -> None:
        """The car has moved, so the line is somewhere else seen from it."""
        if self.place is not None:
            cos, sin = math.cos(turned_rad), math.sin(turned_rad)
            x, y = self.place - (forward_m, left_m)
            self.place = np.array([x * cos + y * sin, y * cos - x * sin])
            self.turned_rad -= turned_rad

    def blue_places(self, image: np.ndarray, things: np.ndarray) -> np.ndarray:
        """Where on the floor something blue is, seen from the car.

        `things`: places where the distance sensors see something.
        """
        part = cv2.GaussianBlur(image[self._rows], (3, 3), 0).astype(np.int16)
        blue = part[..., 2]
        bluer = blue - part[..., :2].max(axis=2)  # than red and green
        # White lines and a grey floor can have a tint, but only a small one for their brightness
        is_blue = (bluer - np.median(bluer) > self._c.bluer) & (bluer > self._c.saturation * blue)
        is_blue &= self._near
        places = self._floor[is_blue]
        if not len(places):
            return places
        direction, far = self._from_camera(places)
        thing, thing_far = self._from_camera(things)
        nearest = np.full(SLICES, SENSORS_SEE_M)
        for beside in range(-HIDES_SLICES, HIDES_SLICES + 1):
            np.minimum.at(nearest, np.clip(thing + beside, 0, SLICES - 1), thing_far)
        return places[far < nearest[direction] * BEFORE_A_THING]

    def _from_camera(self, places: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The direction, as the number of a narrow slice, and the distance."""
        x, y = places[:, 0] - self._camera.forward_offset_m, places[:, 1]
        slices = (np.arctan2(y, x) / (2 * math.pi) + 0.5) * SLICES
        return np.clip(slices.astype(int), 0, SLICES - 1), np.hypot(x, y)

    def look(self, image: np.ndarray, things: np.ndarray) -> None:
        places = self.blue_places(image, things)
        found = self._fit(places)
        if found is None:
            self._seen = 0
            self._lost += 1
            if self._lost >= LOST_IMAGES and self.bar_m is None:
                self.active, self.place = False, None  # back to the road
            return
        place, turned = found
        self._seen, self._lost = self._seen + 1, 0
        if self.place is None or not self.active:
            self.place, self.turned_rad, self.bar_m = place, turned, None
        else:
            # Move the old line a part of the way to the new one. The point on it stays beside the
            # same place of the line, because the bar is measured from there.
            share = self._c.filter_share
            ahead, aside = _directions(self.turned_rad)
            off = float((place - self.place) @ aside)
            tilt = math.remainder(turned - self.turned_rad, 2 * math.pi)
            # Measured at the same place along the line
            off -= math.tan(tilt) * float((place - self.place) @ ahead)
            self.place = self.place + share * off * aside
            self.turned_rad += share * tilt
        self._look_for_the_bar(places)

    def _fit(self, places: np.ndarray) -> tuple[np.ndarray, float] | None:
        """A point on the line and its direction."""
        c = self._c
        if len(places) < c.least_points:
            return None
        if self.active and self.place is not None:
            place, turned = self.place, self.turned_rad
        else:  # the longest direction of everything blue that is near
            place = places.mean(axis=0)
            _, _, axes = np.linalg.svd(places - place, full_matrices=False)
            turned = math.atan2(*(axes[0][::-1] * np.sign(axes[0][0] or 1.0)))
        for _ in range(3):
            ahead, aside = _directions(turned)
            on_it = places[np.abs((places - place) @ aside) < c.width_m]
            if len(on_it) < c.least_points:
                return None
            if not self.active and len(on_it) < c.least_on_line * len(places):
                return None
            along = (on_it - on_it.mean(axis=0)) @ ahead
            # When only its end is left to see, the direction cannot be measured any more
            if along.max() - along.min() < c.least_length_m:
                return (on_it.mean(axis=0), turned) if self.active else None
            place = on_it.mean(axis=0)
            slope = float(along @ ((on_it - place) @ aside)) / float(along @ along)
            turned += math.atan(slope)
        return place, turned

    def _look_for_the_bar(self, places: np.ndarray) -> None:
        c = self._c
        ahead, aside = _directions(self.turned_rad)
        beside = (places - self.place) @ aside
        far = (places - self.place) @ ahead
        near = places[:, 0] < c.bar_from_m
        left = near & (beside > c.width_m) & (beside < c.bar_half_m)
        right = near & (beside < -c.width_m) & (beside > -c.bar_half_m)
        if min(left.sum(), right.sum()) < c.least_bar_points:
            return
        bar = float(np.median(far[left]) + np.median(far[right])) / 2
        # The nearer, the better the camera measures it, so the newest counts a lot
        self.bar_m = bar if self.bar_m is None else self.bar_m + c.bar_share * (bar - self.bar_m)

    def bar(self) -> BarPose | None:
        if self.place is None or self.bar_m is None:
            return None
        x, y = self.place + self.bar_m * _directions(self.turned_rad)[0]
        return BarPose(float(x), float(y), self.turned_rad)

    def command(self, image: np.ndarray, things: np.ndarray) -> Command | None:
        """None as long as there is no line to follow."""
        c = self._c
        self.look(image, things)
        if not self.active:
            if self._seen < c.seen_images:
                return None
            self.active = True
        ahead, aside = _directions(self.turned_rad)
        bar = self.bar()
        # How far the line goes on, ahead of the rear axle
        left_m = math.inf if bar is None else float(np.array([bar.forward_m, bar.left_m]) @ ahead)
        if left_m <= c.stop_before_m:
            self.arrived = True
        beside = float(-self.place @ aside)  # of the car, to the left of the line
        x, y = -beside * aside + c.lookahead_m * ahead
        angle = math.atan2(2 * self._car.wheelbase_m * math.sin(math.atan2(y, x)), math.hypot(x, y))
        steering = min(max(angle / self._car.max_steer_rad, -1.0), 1.0)
        if self.arrived:
            return Command(steering, 0.0)
        slower = c.slow_mps + c.slower_per_m * max(left_m - c.stop_before_m, 0.0)
        return Command(steering, min(c.speed_mps, slower))


def _directions(turned_rad: float) -> tuple[np.ndarray, np.ndarray]:
    """Along the line, and to the left of it."""
    cos, sin = math.cos(turned_rad), math.sin(turned_rad)
    return np.array([cos, sin]), np.array([-sin, cos])
