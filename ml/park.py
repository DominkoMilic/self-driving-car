"""The small network that parks a car, and the drives of many such cars at the same time.

It does not see the camera image. Its inputs are:
    12  how close the nearest thing is to each distance sensor (0 = farther than 0.5 m, 1 = contact)
     2  the steering and speed of its last command
     5  where the car is, seen from the space: how far before the goal, how far beside the line
        through the middle of the space, both again enlarged for the last centimetres, and how
        far the car must still turn
     1  how far the car has turned since its start
Parking takes several moves. To park backwards, a car first drives past the space, and then it must
do the opposite at the same place. So it has one network for every move: forwards past the space,
back into it, and for parking sideways forwards again to stand straight. The next one takes over
when the car stops or changes direction. With a single network, the moves spoiled each other.

The network is not told the direction to the goal. With it, the cars soon learned to drive straight
there, arrived diagonally in front of a right-angle space and never got out of this habit.
Its outputs are steering and speed, forwards or backwards.

A space on the left is a mirror image of one on the right. So for a space on the left, the network
gets mirrored inputs and its steering is mirrored back. It only has to learn one side.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from car.config import (
    CONFIG_DIR,
    CarConfig,
    DistanceRingConfig,
    EvolveParkingConfig,
    ParkingConfig,
    ParkingGuardConfig,
    SpaceFinderConfig,
    load_config,
)
from car.parking_guard import ParkingGuard
from car.second_try import SecondTry
from car.space_finder import SpaceFinder
from ml.shortest_way import shortest_way_m
from sim.parking import CAR_MIDDLE_M, SEEN_M, Errors, Lot, ParkingBatch, told_spaces

NEAR_M = 0.5
INPUTS = 20
OUTPUTS = 2
SPEED_MPS = 0.4  # the fastest command, forwards and backwards
FINE_M = 0.1  # within about this distance the network sees the place of the goal enlarged
TURN_EARLIER_M = 0.1  # a car may change direction this far before the ideal place
AWAY_M = 1.0  # a car this much farther from its goal than at the start has left the lot
STUCK_S = 1.5  # a car that stood still this long gets the same inputs again and never moves on
FIND_EVERY = 2  # control periods between two looks for the space, to save time
DEAD_ZONE_MPS = 0.04  # slower commands mean standing still, as with a real motor


Place = tuple[float, float, float]  # forward, left and turn, seen from the car
# From the inputs, the number of the move and which cars still drive: mirrored steering, and speed
Policy = Callable[[np.ndarray, np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]


@dataclass(frozen=True)
class ParkingRun:
    end: str  # "parked", "hit", "stuck", "outside", "left", "refused" or "time limit"
    time_s: float
    first_goal: Place
    last_goal: Place
    x: np.ndarray
    y: np.ndarray
    heading: np.ndarray
    steering: np.ndarray
    spaces: np.ndarray  # free space of every sensor at every step
    # The place where a good way changes from forwards to backwards, seen from the car, as long as
    # the car has not been there. And how long a good way is from there.
    first_turn: Place | None = None
    last_turn: Place | None = None
    from_turn_m: float = 0.0
    tries: int = 1

    @property
    def off_goal_m(self) -> float:
        """How far the rear axle ended from where it should be."""
        return math.hypot(*self.last_goal[:2])


def one_network(hidden: int) -> int:
    return (INPUTS + 1) * hidden + (hidden + 1) * OUTPUTS


def weight_count(hidden: int, networks: int = 2) -> int:
    return networks * one_network(hidden)


def commands(
    weights: np.ndarray, inputs: np.ndarray, hidden: int, move: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Steering and speed of every car. Row i of the weights belongs to row i of the inputs.

    `move` counts from 0. The last network also does all the moves after its own.
    """
    count = len(weights)
    networks = weights.reshape(count, -1, one_network(hidden))
    weights = networks[np.arange(count), np.minimum(move, networks.shape[1] - 1)]
    split = (INPUTS + 1) * hidden
    first = weights[:, :split].reshape(count, INPUTS + 1, hidden)
    second = weights[:, split:].reshape(count, hidden + 1, OUTPUTS)
    ones = np.ones((count, 1))
    neurons = np.tanh(np.einsum("ci,cih->ch", np.hstack([inputs, ones]), first))
    out = np.tanh(np.einsum("ch,cho->co", np.hstack([neurons, ones]), second))
    speed = out[:, 1] * SPEED_MPS
    return out[:, 0], np.where(np.abs(speed) < DEAD_ZONE_MPS, 0.0, speed)


def network_inputs(
    spaces: np.ndarray,
    steering: np.ndarray,
    speed: np.ndarray,
    goal: tuple[np.ndarray, np.ndarray, np.ndarray],
    turned: np.ndarray,
    side: np.ndarray,
) -> np.ndarray:
    near = 1 - np.minimum(spaces, NEAR_M) / NEAR_M
    mirrored = np.roll(near[:, ::-1], 1, axis=1)  # the sensor ahead stays, left becomes right
    near = np.where((side > 0)[:, None], mirrored, near)
    forward, left, turn = goal
    before = forward * np.cos(turn) + left * np.sin(turn)
    beside = -side * (forward * np.sin(turn) - left * np.cos(turn))
    rest = [
        -side * steering,
        speed / SPEED_MPS,
        before,
        beside,
        np.tanh(before / FINE_M),
        np.tanh(beside / FINE_M),
        -side * turn,
        -side * turned,
    ]
    return np.hstack([near, np.stack(rest, axis=1)])


def distance_to_goal(
    goal: tuple[np.ndarray, np.ndarray, np.ndarray], turn_cost_m: float = 0.0
) -> np.ndarray:
    """Metres to the goal, and for every radian that is still to turn `turn_cost_m` more."""
    forward, left, turn = goal
    return np.hypot(forward, left) + turn_cost_m * np.abs(turn)


def park_all(
    weights: np.ndarray,
    lots: list[Lot],
    hidden: int,
    *,
    car: CarConfig | None = None,
    ring: DistanceRingConfig | None = None,
    config: ParkingConfig | None = None,
    errors: Errors | None = None,
    guard: ParkingGuardConfig | None = None,
    finder: SpaceFinderConfig | None = None,
    tries: int = 1,
    refuse: bool = False,
    policy: Policy | None = None,
) -> list[ParkingRun]:
    """Row i of the weights drives in lot i, until it has parked, hits something or runs late.

    With a `guard`, it cannot drive faster than car/parking_guard.py allows. With a `finder` too, it
    corrects its wrong idea of where the space is, see car/space_finder.py.

    With a `finder`, the car also judges by itself whether it has parked, as a real car must. It may
    be wrong and stand "outside" the lines. If it stands still and knows that it is not inside, then
    it is stuck.

    With more `tries`, a car that is stuck or late drives back and tries again. The time limit holds
    for every try.

    With `refuse`, a car that parks sideways does not reverse into a space that it could not measure
    well, see `SpaceFinder.measured`. It decides once. The other ways do not need this.

    A `policy` gives the commands instead of the networks with these weights.
    """
    car = car or load_config(CarConfig, CONFIG_DIR / "car.yaml")
    ring = ring or load_config(DistanceRingConfig, CONFIG_DIR / "distance_ring.yaml")
    config = config or load_config(ParkingConfig, CONFIG_DIR / "parking.yaml")
    world = ParkingBatch(lots, car, ring, config, errors)
    side = np.array([lot.side for lot in lots], dtype=float)
    count = len(lots)
    steering, speed = world.steer / car.max_steer_rad, world.speed.copy()  # as if told before
    delay = np.zeros(count, dtype=int)
    if errors:
        delay = np.rint(errors.delay_s * car.control_rate_hz).astype(int)
        rngs = [np.random.default_rng([lot.seed, 12]) for lot in lots]
    guarding = ParkingGuard(count, guard, ring, car, world.steer, world.speed) if guard else None
    finding = None
    if guarding and finder and errors:
        finding = SpaceFinder(told_spaces(lots, errors), finder, ring)
        told_goal = np.array([lot.goal for lot in lots]) + errors.goal
    sent = [(steering, speed)] * (1 + int(delay.max()))  # the newest command first
    everyone = np.arange(count)
    steps = np.zeros(count, dtype=int)
    ends = np.full(count, "time limit", dtype="<U10")
    moving = np.ones(count, dtype=bool)
    still = np.zeros(count, dtype=int)
    start = world.heading.copy()
    move = (speed < 0).astype(int)  # 0 is the drive forwards past the space, 1 the way back
    direction = np.sign(speed)
    turns = np.array([lot.turn or lot.goal for lot in lots])
    been_there = np.array([lot.turn is None or lot.start_speed_mps < 0 for lot in lots])
    first_turn, first_been_there = world.in_car_frame(turns), been_there
    first_goal = world.goal_in_car_frame()
    first = distance_to_goal(first_goal)
    log: dict[str, list[np.ndarray]] = {k: [] for k in ("x", "y", "heading", "steering", "spaces")}
    limit = round(config.time_limit_s * car.control_rate_hz)
    again = SecondTry(count, limit)
    tried = np.ones(count, dtype=int)
    asks = refuse and finding is not None
    decided = np.array([not asks or lot.way != "sideways" for lot in lots])
    began = np.zeros(count, dtype=int)  # the step in which the last try, or the way back, began
    for step in range(limit * (2 * tries - 1)):
        if not moving.any():
            break
        if guarding:
            readings = world.readings_of_all(moving)
            if errors:  # every zone has its own noise, if it sees something
                noise = np.stack([rng.standard_normal(readings.shape[1]) for rng in rngs])
                noisy = np.maximum(readings + errors.sensor_noise_m[:, None] * noise, 0.0)
                readings = np.where(readings < SEEN_M, np.minimum(noisy, SEEN_M), readings)
            if finding and step % FIND_EVERY == 0:
                finding.look(readings, world.x, world.y, world.heading, moving)
                world.believe(finding.found(told_goal, CAR_MIDDLE_M))
            readings = guarding.smooth(readings)
            spaces = np.full((count, ring.sensors), SEEN_M)
            spaces[moving] = world.spaces(readings[moving])
        else:
            spaces = world.free_space_m(moving)
            if errors:
                noise = np.stack([rng.standard_normal(spaces.shape[1]) for rng in rngs])
                spaces = np.maximum(spaces + errors.sensor_noise_m[:, None] * noise, 0.0)
        turned = world.heading - start
        move += (direction != 0) & (np.sign(speed) != direction)  # stopped, or the other direction
        direction = np.sign(speed)
        move = np.where(direction < 0, np.maximum(move, 1), move)
        goal = world.goal_in_car_frame(believed=True)
        inputs = network_inputs(spaces, steering, speed, goal, turned, side)
        if policy:
            mirrored, speed = policy(inputs, move, moving)
        else:
            mirrored, speed = commands(weights, inputs, hidden, move)
        steering, speed = again.commands(-side * mirrored, speed)
        if guarding:
            steering, speed = guarding.limit(readings, steering, np.where(moving, speed, 0.0))
        again.remember(steering, speed, moving)
        for name, value in zip(
            log, (world.x, world.y, world.heading, steering, spaces), strict=True
        ):
            log[name].append(value.copy())
        steps += moving
        if not decided.all():
            entering = (speed < 0) & ~decided
            refused = entering & moving & (finding.measured() < finder.least_cars)
            ends[refused] = "refused"
            moving, decided = moving & ~refused, decided | entering
        sent = [(steering, speed), *sent[:-1]]
        late_steering, late_speed = np.array(sent)[delay, :, everyone].T
        x, y, heading = world.x, world.y, world.heading
        world.advance(late_steering, late_speed, moving)
        if guarding:
            dx, dy, cos, sin = world.x - x, world.y - y, np.cos(heading), np.sin(heading)
            guarding.moved(dx * cos + dy * sin, -dx * sin + dy * cos, world.heading - heading)
        been_there = been_there | (world.x >= turns[:, 0] - TURN_EARLIER_M)
        still = np.where((speed == 0) & (np.abs(world.speed) < 0.001), still + 1, 0)
        distance = distance_to_goal(world.goal_in_car_frame())
        content = np.ones(count, dtype=bool)
        if finding:
            content = world.in_space(believed=True, spare_m=finder.spare_m)
        stuck = still >= STUCK_S * car.control_rate_hz
        for end, now in (
            ("hit", world.hit),
            ("parked", world.parked & content & ~again.going_back),
            ("outside", stuck & content & (finding is not None) & ~again.going_back),
            ("left", distance > first + AWAY_M),
        ):
            ends[moving & now] = end
            moving = moving & ~now
        ready = again.arrived(still > 0) & moving
        move, direction = np.where(ready, 0, move), np.where(ready, 0.0, direction)
        began, still = np.where(ready, step + 1, began), np.where(ready, 0, still)
        tried += ready
        for end, now in (
            ("stuck", stuck & (still > 0)),
            ("time limit", step + 1 - began >= limit),
        ):
            failed = moving & now
            more = failed & (tried < tries) & ~again.going_back
            again.start(more)
            began, still = np.where(more, step + 1, began), np.where(more, 0, still)
            ends[failed & ~more] = end
            moving = moving & ~(failed & ~more)
    last_goal, last_turn = world.goal_in_car_frame(), world.in_car_frame(turns)
    columns = {k: np.array(v) for k, v in log.items()}
    return [
        ParkingRun(
            str(ends[i]),
            steps[i] / car.control_rate_hz,
            tuple(float(v[i]) for v in first_goal),
            tuple(float(v[i]) for v in last_goal),
            **{k: v[: steps[i], i] for k, v in columns.items()},
            first_turn=None if first_been_there[i] else tuple(float(v[i]) for v in first_turn),
            last_turn=None if been_there[i] else tuple(float(v[i]) for v in last_turn),
            from_turn_m=lots[i].from_turn_m,
            tries=int(tried[i]),
        )
        for i in range(count)
    ]


def way_left_m(
    runs: list[ParkingRun], goals: np.ndarray, turns: list[Place | None], curve_m: float
) -> np.ndarray:
    """Shortest way to the goal, by the place to change direction if the car has not been there.

    The shortest way alone goes through parked cars. So it would be a mistake to drive past a space.
    """
    straight_there = shortest_way_m(*goals, curve_m)
    to_turn = shortest_way_m(*np.array([turn or (0.0, 0.0, 0.0) for turn in turns]).T, curve_m)
    from_turn = np.array([run.from_turn_m for run in runs])
    return np.where([turn is None for turn in turns], straight_there, to_turn + from_turn)


def scores(runs: list[ParkingRun], config: EvolveParkingConfig, time_limit_s: float) -> np.ndarray:
    """One score for every drive. 100 would be a car that stands perfectly in its space at once."""
    first = np.array([run.first_goal for run in runs]).T
    last = np.array([run.last_goal for run in runs]).T
    away = distance_to_goal(tuple(last), config.turn_cost_m)
    if config.curve_m:
        way = way_left_m(runs, first, [run.first_turn for run in runs], config.curve_m)
        left_over = way_left_m(runs, last, [run.last_turn for run in runs], config.curve_m)
        left_over /= np.maximum(way, config.closer_from_m)
        most = 2.0  # driving away costs points
    else:
        left_over = away / distance_to_goal(tuple(first), config.turn_cost_m)
        most = 1.0
    ends = np.array([run.end for run in runs])
    times = np.array([run.time_s for run in runs])
    points = config.closer * (1 - np.minimum(left_over, most))
    points += config.precise * np.exp(-away / config.precise_m)
    points += (ends == "parked") * (config.parked + config.quick * (1 - times / time_limit_s))
    return points - (ends == "hit") * config.hit_punishment


def score(run: ParkingRun, config: EvolveParkingConfig, time_limit_s: float) -> float:
    return float(scores([run], config, time_limit_s)[0])
