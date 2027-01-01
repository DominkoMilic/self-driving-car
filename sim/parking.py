"""Random parking lots, and a simulator that moves many cars in them at the same time.

A lot is a lane along the x axis with a row of spaces on each side. The wanted space is at x = 0
and the car drives towards it in the direction of +x. Evolution needs thousands of drives, so
`ParkingBatch` calculates all cars together. Its physics and sensors give the same values as
`sim/physics.py` and `car/surround.py` (tested).
"""

import math
from dataclasses import dataclass, replace

import numpy as np

from car.config import CarConfig, DistanceRingConfig, ParkingConfig, ParkingErrorsConfig
from car.space_finder import WantedSpaces
from car.surround import PLACES_PER_SLICE, ring_zones, slice_rad
from sim.obstacles import CAR_FRONT_M, CAR_HALF_WIDTH_M, CAR_REAR_M

KINDS = ("right angle", "slanted", "beside")
WAYS = ("forwards", "backwards", "sideways")

CAR_MIDDLE_M = (CAR_FRONT_M + CAR_REAR_M) / 2  # of the body, ahead of the rear axle
CAR_HALF_LENGTH_M = (CAR_FRONT_M - CAR_REAR_M) / 2
CURVE_M = 0.4  # radius of the curve into a space, a little more than the tightest (0.36 m)
TIGHT_CURVE_M = 0.37  # the curves for parking sideways, where there is less space
S_TURN_RAD = 0.9  # how far the car turns in them
ROLLING_MPS = 0.3  # speed of a car that starts in the middle of its way
SPEED_UP_M = 0.1  # it would need this far from the start to reach it
IN_FRONT_M = 0.25  # the easiest start is this far from the goal
SEEN_M = 0.6  # the sensors of `ParkingBatch` report nothing farther away than this


@dataclass(frozen=True)
class Box:
    """A rectangle on the floor: a parked car or a space."""

    x_m: float
    y_m: float
    heading_rad: float
    half_length_m: float
    half_width_m: float


@dataclass(frozen=True)
class Lot:
    seed: int
    kind: str
    way: str
    lane_width_m: float
    spaces: list[Box]
    wanted: Box
    parked: list[Box]
    start: tuple[float, float, float]  # rear axle x, y and heading
    goal: tuple[float, float, float]  # the same when parked perfectly
    side: int  # 1 if the wanted space is on the left, -1 if on the right
    # Easy lots start the car in the middle of a good way, where it would already be moving
    start_speed_mps: float = 0.0
    start_curvature: float = 0.0  # 1 / radius of the curve it drives, positive to the left
    # Where a good way changes from forwards to backwards, and how long it is from there
    turn: tuple[float, float, float] | None = None
    from_turn_m: float = 0.0


def generate_lot(
    seed: int,
    way: str,
    config: ParkingConfig,
    difficulty: float = 1.0,
    whole_way: bool = False,
) -> Lot:
    """A random lot. Parking forwards and backwards uses right angles and slanted spaces.

    In an easier lot the car also starts nearer: somewhere on a good way into its space. So
    evolution learns the end of the way first, and then more and more of it. With `whole_way` it
    starts at the beginning all the same.
    """
    if way not in WAYS:
        raise ValueError(f"way must be one of {WAYS}, not {way!r}")
    rng = np.random.default_rng([seed, WAYS.index(way)])

    def pick(ends: tuple[float, float]) -> float:
        return ends[0] + difficulty * rng.uniform() * (ends[1] - ends[0])

    def around(limit: float) -> float:
        return difficulty * rng.uniform(-limit, limit)

    kind = "beside" if way == "sideways" else KINDS[int(rng.integers(2))]
    side = int(rng.choice((1, -1)))
    lane = pick(config.lane_width_m)
    if kind == "beside":
        angle, width, length = 0.0, pick(config.beside_width_m), pick(config.beside_length_m)
        pitch, depth = length, width / 2
    else:
        slant = pick(config.slant_rad)
        angle = math.pi / 2 if kind == "right angle" else slant
        if way == "backwards":
            angle = math.pi - angle  # slanted towards a car that drives past and then reverses
        width, length = pick(config.space_width_m), pick(config.space_length_m)
        pitch = width / math.sin(angle)
        depth = (length * math.sin(angle) + width * abs(math.cos(angle))) / 2  # to the middle

    spaces, parked = [], []
    for row in (side, -side):
        shift = 0.0 if row == side else rng.uniform(-0.5, 0.5) * pitch
        for i in range(-config.neighbours, config.neighbours + 1):
            space = Box(
                i * pitch + shift, row * (lane / 2 + depth), row * angle, length / 2, width / 2
            )
            spaces.append(space)
            if (row == side and i == 0) or rng.uniform() >= config.occupied:
                continue
            aside = rng.uniform(-1, 1) * config.parked_aside_m
            parked.append(
                Box(
                    space.x_m - aside * math.sin(space.heading_rad),
                    space.y_m + aside * math.cos(space.heading_rad),
                    space.heading_rad + rng.uniform(-1, 1) * config.parked_turn_rad,
                    CAR_HALF_LENGTH_M,
                    CAR_HALF_WIDTH_M,
                )
            )
    wanted = spaces[config.neighbours]
    heading = wanted.heading_rad + (math.pi if way == "backwards" else 0.0)
    goal = (
        wanted.x_m - CAR_MIDDLE_M * math.cos(heading),
        wanted.y_m - CAR_MIDDLE_M * math.sin(heading),
        heading,
    )
    before = pick(config.start_before_m)
    aside, turn = around(config.start_aside_m), around(config.start_turn_rad)
    # Never farther out than the difficulty. Otherwise most starts are easy and a few are not, and
    # the lots get harder although the cars never learned the hard part.
    share = 1.0 if whole_way else difficulty ** rng.uniform(1, 2)
    spare = max(length / 2 - CAR_HALF_LENGTH_M - 0.01, 0.0)
    (x, y, heading), speed, curvature = _on_the_way_in(goal, way, before, share, spare)
    start = (x, y + share * aside, heading + share * turn)
    return Lot(
        seed,
        kind,
        way,
        lane,
        spaces,
        wanted,
        parked,
        start,
        goal,
        side,
        speed,
        curvature,
        *_turn(goal, way, spare),
    )


def parked_the_other_way(lot: Lot) -> Lot:
    """The same lot with the car the other way round in its space: backwards, not forwards."""
    other = {"forwards": "backwards", "backwards": "forwards"}[lot.way]
    heading = lot.wanted.heading_rad + (math.pi if other == "backwards" else 0.0)
    goal = (
        lot.wanted.x_m - CAR_MIDDLE_M * math.cos(heading),
        lot.wanted.y_m - CAR_MIDDLE_M * math.sin(heading),
        heading,
    )
    turn, from_turn_m = _turn(goal, other, 0.0)
    return replace(lot, way=other, goal=goal, turn=turn, from_turn_m=from_turn_m)


def _turn(
    goal: tuple[float, float, float], way: str, spare: float
) -> tuple[tuple[float, float, float] | None, float]:
    """Where a good way changes from forwards to backwards, and how long it is from there."""
    if way == "forwards":
        return None, 0.0
    parts = _way_out(goal, 1) if way == "backwards" else _way_out_sideways(goal, spare)
    return _drive(goal, parts, math.inf), sum(abs(length) for length, _ in parts)


def _on_the_way_in(
    goal: tuple[float, float, float], way: str, before: float, share: float, spare: float = 0.0
) -> tuple[tuple[float, float, float], float, float]:
    """A place on a good way into the space, and the speed and curve of a car that is there.

    `share` 1 is the start of this way in the lane, `before` metres before the space. 0 is right
    in front of the space. The way is calculated from its end: how would the car come out again?
    `spare` is how far it can move back inside a space for parking sideways.
    """
    out = -1 if way == "forwards" else 1
    parts = _way_out(goal, out) if way != "sideways" else _way_out_sideways(goal, spare)
    lane_x = _drive(goal, parts, math.inf)[0]
    parts.append((-before - lane_x, 0.0))
    total = sum(abs(length) for length, _ in parts)
    distance = IN_FRONT_M + share * (total - IN_FRONT_M)
    speed = ROLLING_MPS * min((total - distance) / SPEED_UP_M, 1.0)
    ends = np.cumsum([abs(length) for length, _ in parts])
    length, curvature = parts[min(int(np.searchsorted(ends, distance)), len(parts) - 1)]
    return _drive(goal, parts, distance), -math.copysign(speed, length), curvature


Parts = list[tuple[float, float]]  # length (negative: backwards) and how much is turned per metre


def _way_out(goal: tuple[float, float, float], out: int) -> Parts:
    """Straight out of the space, then one curve into the direction of the lane."""
    _, y, heading = goal
    heading = math.remainder(heading, 2 * math.pi)
    radius = -math.copysign(CURVE_M, heading) * out  # positive when the curve is a left turn
    straight = -(y - radius * (1 - math.cos(heading))) / (out * math.sin(heading))
    return [(out * straight, 0.0), (out * CURVE_M * abs(heading), 1 / radius)]


def _way_out_sideways(goal: tuple[float, float, float], spare: float) -> Parts:
    """Back inside the space, then forwards into the lane in an S."""
    _, y, _ = goal
    curve = TIGHT_CURVE_M * S_TURN_RAD
    straight = (abs(y) - 2 * TIGHT_CURVE_M * (1 - math.cos(S_TURN_RAD))) / math.sin(S_TURN_RAD)
    turn = math.copysign(1 / TIGHT_CURVE_M, y)
    return [(-spare, 0.0), (curve, -turn), (straight, 0.0), (curve, turn)]


def _drive(
    start: tuple[float, float, float], parts: Parts, distance: float
) -> tuple[float, float, float]:
    """Where the car is after this distance along straight and curved parts."""
    x, y, heading = start
    heading = math.remainder(heading, 2 * math.pi)
    for length, curvature in parts:
        driven = math.copysign(min(abs(length), distance), length)
        distance -= abs(driven)
        if curvature == 0:
            x, y = x + driven * math.cos(heading), y + driven * math.sin(heading)
            continue
        after = heading + driven * curvature
        x += (math.sin(after) - math.sin(heading)) / curvature
        y -= (math.cos(after) - math.cos(heading)) / curvature
        heading = after
    return x, y, heading


@dataclass(frozen=True)
class Errors:
    """What is not perfect about every car of a batch. One value per car."""

    goal: np.ndarray  # how far off x, y and heading of the goal are that the car believes in
    sensor_noise_m: np.ndarray
    delay_s: np.ndarray
    steer_lag_scale: np.ndarray
    steer_offset_rad: np.ndarray
    speed_scale: np.ndarray


def random_errors(
    seeds: list[int], config: ParkingErrorsConfig, scale: float | np.ndarray = 1.0
) -> Errors:
    """The same errors for the same lot. `scale` 0 is a perfect car."""
    draws = np.array([np.random.default_rng([seed, 11]).uniform(size=7) for seed in seeds])

    def around(column: int, limit: float) -> np.ndarray:
        return scale * limit * (2 * draws[:, column] - 1)

    def between(column: int, ends: tuple[float, float], perfect: float) -> np.ndarray:
        return perfect + scale * (ends[0] + draws[:, column] * (ends[1] - ends[0]) - perfect)

    place, turn = config.place_error_m, config.place_error_turn_rad
    return Errors(
        goal=np.stack([around(0, place), around(1, place), around(2, turn)], axis=1),
        sensor_noise_m=np.ones(len(seeds)) * scale * config.sensor_noise_m,
        delay_s=between(3, config.delay_s, 0.0),
        steer_lag_scale=between(4, config.steer_lag_scale, 1.0),
        steer_offset_rad=between(5, config.steer_offset_rad, 0.0),
        speed_scale=between(6, config.speed_scale, 1.0),
    )


def told_spaces(lots: list[Lot], errors: Errors) -> WantedSpaces:
    """What every car believes about its space before it has looked around."""
    true = np.array([lot.goal for lot in lots])
    goal = true + errors.goal
    beside = np.array([lot.way == "sideways" for lot in lots])
    half = [(lot.wanted.half_length_m, lot.wanted.half_width_m) for lot in lots]
    length, width = 2 * np.array(half).T
    sin = np.abs(np.sin(true[:, 2]))
    return WantedSpaces(
        middle=goal[:, :2] + CAR_MIDDLE_M * _directions(goal[:, 2]),
        lane_rad=errors.goal[:, 2],  # the lane leads along x
        slant_rad=true[:, 2],
        side=np.array([float(lot.side) for lot in lots]),
        pitch_m=np.where(beside, length, width / np.where(beside, 1.0, sin)),
        beside=beside,
    )


class ParkingBatch:
    """Many cars, each in its own lot. Time moves for all of them together."""

    def __init__(
        self,
        lots: list[Lot],
        car: CarConfig,
        ring: DistanceRingConfig,
        config: ParkingConfig,
        errors: Errors | None = None,
    ) -> None:
        self._car = car
        self._ring = ring
        self._config = config
        count = len(lots)
        self.x, self.y, self.heading = np.array([lot.start for lot in lots]).T.copy()
        curvature = np.array([lot.start_curvature for lot in lots])
        self.steer = np.clip(
            np.arctan(curvature * car.wheelbase_m), -car.max_steer_rad, car.max_steer_rad
        )
        self.speed = np.array([lot.start_speed_mps for lot in lots])
        self.hit = np.zeros(count, dtype=bool)
        self.time_s = 0.0

        # Parked cars as x, y, heading. Lots with fewer cars get some that are far away.
        self._parked = np.full((count, max(1, *(len(lot.parked) for lot in lots)), 3), 1e3)
        for i, lot in enumerate(lots):
            for k, box in enumerate(lot.parked):
                self._parked[i, k] = box.x_m, box.y_m, box.heading_rad
        self._corners = corners_of(self._parked)
        self._space = np.array(
            [(b.x_m, b.y_m, b.half_length_m, b.half_width_m) for b in (lot.wanted for lot in lots)]
        )
        self._goal = np.array([lot.goal for lot in lots])
        self._still_s = np.zeros(count)
        self._steer_lag_s = np.full(count, car.steer_lag_s)
        self._steer_offset = np.zeros(count)
        self._speed_scale = np.ones(count)
        self._believed_goal = self._goal
        if errors:
            self._steer_lag_s = self._steer_lag_s * errors.steer_lag_scale
            self._steer_offset = errors.steer_offset_rad
            self._speed_scale = errors.speed_scale
            self._believed_goal = self._goal + errors.goal

        zones = ring_zones(ring)
        half = slice_rad(ring) / 2
        angles = np.array([z.angle_rad for z in zones])
        self._zone_places = np.array([(z.forward_m, z.left_m) for z in zones], np.float32)
        self._edges = np.stack(
            [_directions(angles - half), _directions(angles + half)], axis=1
        ).astype(np.float32)
        fan = np.linspace(-half, half, PLACES_PER_SLICE)
        self._fan = _directions(angles[:, None] + fan).astype(np.float32)

    def advance(self, steering: np.ndarray, speed: np.ndarray, moving: np.ndarray) -> None:
        """One control period. Cars that are not `moving`, or that hit something, stay there."""
        c = self._car
        dt = c.physics_step_s
        wanted_steer = np.clip(steering, -1.0, 1.0) * c.max_steer_rad + self._steer_offset
        wanted_speed = np.clip(speed, -c.max_reverse_mps, c.max_speed_mps) * self._speed_scale
        steps = round(1 / c.control_rate_hz / dt)
        for _ in range(steps):
            go = moving & ~self.hit
            steer = self.steer + (wanted_steer - self.steer) * dt / self._steer_lag_s
            speed = self.speed + (wanted_speed - self.speed) * dt / c.speed_lag_s
            x = self.x + speed * np.cos(self.heading) * dt
            y = self.y + speed * np.sin(self.heading) * dt
            heading = self.heading + speed / c.wheelbase_m * np.tan(steer) * dt
            self.steer = np.where(go, steer, self.steer)
            self.speed = np.where(go, speed, self.speed)
            self.x, self.y = np.where(go, x, self.x), np.where(go, y, self.y)
            self.heading = np.where(go, heading, self.heading)
            self.hit |= self._touching()
        self.time_s += steps * dt
        still = self.in_space() & (np.abs(self.speed) < self._config.parked_speed_mps)
        self._still_s = np.where(still, self._still_s + steps * dt, 0.0)

    @property
    def parked(self) -> np.ndarray:
        return (self._still_s >= self._config.parked_time_s - 1e-9) & ~self.hit

    def goal_in_car_frame(
        self, believed: bool = False
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Where the car should end: forward, left, and how far it must still turn left.

        `believed`: where the car thinks that this is.
        """
        return self.in_car_frame(self._believed_goal if believed else self._goal)

    def in_car_frame(self, places: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """One place (x, y, heading) for every car, as the car sees it."""
        dx, dy = places[:, 0] - self.x, places[:, 1] - self.y
        cos, sin = np.cos(self.heading), np.sin(self.heading)
        turn = np.remainder(places[:, 2] - self.heading + np.pi, 2 * np.pi) - np.pi
        return dx * cos + dy * sin, -dx * sin + dy * cos, turn

    def believe(self, goal: np.ndarray) -> None:
        """The cars now think that their goals are here: x, y and heading."""
        self._believed_goal = goal

    def in_space(self, believed: bool = False, spare_m: float = 0.0) -> np.ndarray:
        """Whether the whole body is inside the wanted space and points the right way.

        `believed`: whether the car thinks so. It does not know exactly where the space is.
        `spare_m`: with so much room left to every line.
        """
        goal = self._believed_goal if believed else self._goal
        turn = self.in_car_frame(goal)[2]
        cos, sin = np.abs(np.cos(turn)), np.abs(np.sin(turn))
        # The middle of the car, seen from the middle of the space
        c, s = np.cos(goal[:, 2]), np.sin(goal[:, 2])
        dx = self.x + CAR_MIDDLE_M * np.cos(self.heading) - (goal[:, 0] + CAR_MIDDLE_M * c)
        dy = self.y + CAR_MIDDLE_M * np.sin(self.heading) - (goal[:, 1] + CAR_MIDDLE_M * s)
        along, across = np.abs(dx * c + dy * s), np.abs(-dx * s + dy * c)
        reach_along = CAR_HALF_LENGTH_M * cos + CAR_HALF_WIDTH_M * sin
        reach_across = CAR_HALF_LENGTH_M * sin + CAR_HALF_WIDTH_M * cos
        inside = (along + reach_along + spare_m <= self._space[:, 2]) & (
            across + reach_across + spare_m <= self._space[:, 3]
        )
        return inside & (np.abs(turn) <= self._config.parked_angle_rad)

    def _touching(self) -> np.ndarray:
        """Two rectangles overlap if they overlap along the directions of all their sides."""
        x = self.x + CAR_MIDDLE_M * np.cos(self.heading)
        y = self.y + CAR_MIDDLE_M * np.sin(self.heading)
        dx, dy = self._parked[..., 0] - x[:, None], self._parked[..., 1] - y[:, None]
        turn = self._parked[..., 2] - self.heading[:, None]
        cos, sin = np.abs(np.cos(turn)), np.abs(np.sin(turn))
        reach_length = CAR_HALF_LENGTH_M * (1 + cos) + CAR_HALF_WIDTH_M * sin
        reach_width = CAR_HALF_WIDTH_M * (1 + cos) + CAR_HALF_LENGTH_M * sin
        apart = np.zeros(dx.shape, dtype=bool)
        for heading in (self.heading[:, None], self._parked[..., 2]):
            c, s = np.cos(heading), np.sin(heading)
            apart |= np.abs(dx * c + dy * s) > reach_length
            apart |= np.abs(-dx * s + dy * c) > reach_width
        return ~apart.all(axis=1)

    def readings(self, wanted: np.ndarray | slice = slice(None)) -> np.ndarray:
        """Distance that every zone of every wanted car measures, at most SEEN_M."""
        heading = self.heading[wanted]
        cos, sin = np.cos(heading), np.sin(heading)
        dx = self._corners[wanted, ..., 0] - self.x[wanted, None, None]
        dy = self._corners[wanted, ..., 1] - self.y[wanted, None, None]
        forward = dx * cos[:, None, None] + dy * sin[:, None, None]
        left = -dx * sin[:, None, None] + dy * cos[:, None, None]
        corners = np.stack([forward, left], axis=-1).astype(np.float32)
        starts = corners.reshape(len(heading), -1, 2)
        ends = np.roll(corners, -1, axis=2).reshape(len(heading), -1, 2)
        # Only sides that some sensor can reach, and that face the car, are calculated
        sides = ends - starts
        length = np.hypot(sides[..., 0], sides[..., 1])
        to_car = np.array([CAR_MIDDLE_M, 0.0], np.float32) - starts
        along = (to_car * sides).sum(axis=-1) / length
        outside = (sides[..., 1] * to_car[..., 0] - sides[..., 0] * to_car[..., 1]) / length
        beyond = np.maximum(np.maximum(-along, along - length), 0.0)
        useless = np.hypot(outside, beyond) > SEEN_M + CAR_HALF_LENGTH_M
        useless |= outside < -CAR_HALF_LENGTH_M
        most = int((~useless).sum(axis=1).max(initial=0))
        if most == 0:
            return np.full((len(heading), len(self._zone_places)), SEEN_M, np.float32)
        first = np.argsort(useless, axis=1, kind="stable")[:, :most, None]
        return self._nearest_in_slices(
            np.take_along_axis(starts, first, axis=1), np.take_along_axis(sides, first, axis=1)
        )

    def _nearest_in_slices(self, starts: np.ndarray, sides: np.ndarray) -> np.ndarray:
        """For every slice, the nearest point of all sides of the parked cars inside it."""
        starts, sides = starts[:, None], sides[:, None]
        ax, ay = np.moveaxis(starts - self._zone_places[None, :, None, :], -1, 0)
        sx, sy = sides[..., 0], sides[..., 1]

        # A point a + t * s of the side is inside while it is left of the first edge of the
        # slice and right of the second. Both conditions are linear in t.
        low, high = np.zeros_like(ax), np.ones_like(ax)
        inside = np.ones(ax.shape, dtype=bool)
        for k, sign in ((0, 1.0), (1, -1.0)):
            ex = self._edges[None, :, None, k, 0] * sign
            ey = self._edges[None, :, None, k, 1] * sign
            at_start = ex * ay - ey * ax
            change = ex * sy - ey * sx
            with np.errstate(divide="ignore", invalid="ignore"):
                crossing = -at_start / change
            low = np.where(change > 0, np.maximum(low, crossing), low)
            high = np.where(change < 0, np.minimum(high, crossing), high)
            inside &= (change != 0) | (at_start >= 0)
        t = np.clip(-(ax * sx + ay * sy) / (sx * sx + sy * sy), low, high)
        squared = (ax + t * sx) ** 2 + (ay + t * sy) ** 2
        squared = np.where(inside & (low <= high), squared, np.float32(SEEN_M**2))
        return np.minimum(np.sqrt(squared.min(axis=2)), SEEN_M)

    def readings_of_all(self, wanted: np.ndarray) -> np.ndarray:
        """Like `readings`, with a row for every car. Cars that are not `wanted` see nothing."""
        every = np.full((len(self.x), len(self._zone_places)), SEEN_M)
        every[wanted] = self.readings(wanted)
        return every

    def free_space_m(self, wanted: np.ndarray | None = None) -> np.ndarray:
        """Like `car.surround.free_space_m`, but for all cars: one value per sensor.

        Cars that are not `wanted` are not calculated and get SEEN_M.
        """
        if wanted is None:
            wanted = np.ones(len(self.x), dtype=bool)
        spaces = np.full((len(self.x), self._ring.sensors), SEEN_M)
        spaces[wanted] = self.spaces(self.readings(wanted))
        return spaces

    def spaces(self, readings: np.ndarray) -> np.ndarray:
        c = self._ring
        place = self._zone_places[None, :, None, :] + readings[..., None, None] * self._fan[None]
        beyond_x = np.maximum(np.abs(place[..., 0] - c.center_forward_m) - c.half_length_m, 0.0)
        beyond_y = np.maximum(np.abs(place[..., 1]) - c.half_width_m, 0.0)
        space = np.hypot(beyond_x, beyond_y).min(axis=2)
        space = np.where(readings >= SEEN_M, SEEN_M, space)
        return np.minimum(space, SEEN_M).reshape(len(readings), c.sensors, c.zones).min(axis=2)


def _directions(angles: np.ndarray) -> np.ndarray:
    return np.stack([np.cos(angles), np.sin(angles)], axis=-1)


def corners_of(cars: np.ndarray) -> np.ndarray:
    """Corners, counter-clockwise, of cars given as middle x, middle y and heading."""
    signs = np.array([(1, 1), (-1, 1), (-1, -1), (1, -1)])
    along = signs[:, 0] * CAR_HALF_LENGTH_M
    across = signs[:, 1] * CAR_HALF_WIDTH_M
    cos, sin = np.cos(cars[..., 2, None]), np.sin(cars[..., 2, None])
    x = cars[..., 0, None] + along * cos - across * sin
    y = cars[..., 1, None] + along * sin + across * cos
    return np.stack([x, y], axis=-1)
