"""The small network that parks a car, and the drives of many such cars at the same time.

It does not see the camera image. Its inputs are:
    12  how close the nearest thing is to each distance sensor (0 = farther than 0.5 m, 1 = contact)
     2  the steering and speed of its last command
     5  where the car is, seen from the space: how far before the goal, how far beside the line
        through the middle of the space, both again enlarged for the last centimetres, and how
        far the car must still turn
     1  how far the car has turned since its start
The network is not told the direction to the goal. With it, the cars soon learned to drive straight
there, arrived diagonally in front of a right-angle space and never got out of this habit.
Its outputs are steering and speed, forwards or backwards.

A space on the left is a mirror image of one on the right. So for a space on the left, the network
gets mirrored inputs and its steering is mirrored back. It only has to learn one side.
"""

import math
from dataclasses import dataclass

import numpy as np

from car.config import (
    CONFIG_DIR,
    CarConfig,
    DistanceRingConfig,
    EvolveParkingConfig,
    ParkingConfig,
    load_config,
)
from ml.shortest_way import shortest_way_m
from sim.parking import Errors, Lot, ParkingBatch

NEAR_M = 0.5
INPUTS = 20
OUTPUTS = 2
SPEED_MPS = 0.4  # the fastest command, forwards and backwards
FINE_M = 0.1  # within about this distance the network sees the place of the goal enlarged
AWAY_M = 1.0  # a car this much farther from its goal than at the start has left the lot
STUCK_S = 1.5  # a car that stood still this long gets the same inputs again and never moves on
DEAD_ZONE_MPS = 0.04  # slower commands mean standing still, as with a real motor


@dataclass(frozen=True)
class ParkingRun:
    end: str  # "parked", "hit", "stuck", "left" or "time limit"
    time_s: float
    first_goal: tuple[float, float, float]  # forward, left and turn, seen from the car
    last_goal: tuple[float, float, float]
    x: np.ndarray
    y: np.ndarray
    heading: np.ndarray
    steering: np.ndarray
    spaces: np.ndarray  # free space of every sensor at every step

    @property
    def off_goal_m(self) -> float:
        """How far the rear axle ended from where it should be."""
        return math.hypot(*self.last_goal[:2])


def weight_count(hidden: int) -> int:
    return (INPUTS + 1) * hidden + (hidden + 1) * OUTPUTS


def commands(weights: np.ndarray, inputs: np.ndarray, hidden: int) -> tuple[np.ndarray, np.ndarray]:
    """Steering and speed of every car. Row i of the weights belongs to row i of the inputs."""
    count = len(weights)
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
) -> list[ParkingRun]:
    """Row i of the weights drives in lot i, until it has parked, hits something or runs late."""
    car = car or load_config(CarConfig, CONFIG_DIR / "car.yaml")
    ring = ring or load_config(DistanceRingConfig, CONFIG_DIR / "distance_ring.yaml")
    config = config or load_config(ParkingConfig, CONFIG_DIR / "parking.yaml")
    world = ParkingBatch(lots, car, ring, config, errors)
    side = np.array([lot.side for lot in lots], dtype=float)
    count = len(lots)
    steering, speed = np.zeros(count), np.zeros(count)
    delay = np.zeros(count, dtype=int)
    if errors:
        delay = np.rint(errors.delay_s * car.control_rate_hz).astype(int)
        rngs = [np.random.default_rng([lot.seed, 12]) for lot in lots]
    sent = [(steering, speed)] * (1 + int(delay.max()))  # the newest command first
    everyone = np.arange(count)
    steps = np.zeros(count, dtype=int)
    ends = np.full(count, "time limit", dtype="<U10")
    moving = np.ones(count, dtype=bool)
    still = np.zeros(count, dtype=int)
    start = world.heading.copy()
    first_goal = world.goal_in_car_frame()
    first = distance_to_goal(first_goal)
    log: dict[str, list[np.ndarray]] = {k: [] for k in ("x", "y", "heading", "steering", "spaces")}
    for _ in range(round(config.time_limit_s * car.control_rate_hz)):
        if not moving.any():
            break
        spaces = world.free_space_m(moving)
        if errors and errors.sensor_noise_m:
            noise = np.stack([rng.standard_normal(spaces.shape[1]) for rng in rngs])
            spaces = np.maximum(spaces + errors.sensor_noise_m * noise, 0.0)
        turned = world.heading - start
        inputs = network_inputs(
            spaces, steering, speed, world.goal_in_car_frame(believed=True), turned, side
        )
        mirrored, speed = commands(weights, inputs, hidden)
        steering = -side * mirrored
        for name, value in zip(
            log, (world.x, world.y, world.heading, steering, spaces), strict=True
        ):
            log[name].append(value.copy())
        steps += moving
        sent = [(steering, speed), *sent[:-1]]
        late_steering, late_speed = np.array(sent)[delay, :, everyone].T
        world.advance(late_steering, late_speed, moving)
        still = np.where((speed == 0) & (np.abs(world.speed) < 0.001), still + 1, 0)
        distance = distance_to_goal(world.goal_in_car_frame())
        for end, now in (
            ("hit", world.hit),
            ("parked", world.parked),
            ("left", distance > first + AWAY_M),
            ("stuck", still >= STUCK_S * car.control_rate_hz),
        ):
            ends[moving & now] = end
            moving = moving & ~now
    last_goal = world.goal_in_car_frame()
    columns = {k: np.array(v) for k, v in log.items()}
    return [
        ParkingRun(
            str(ends[i]),
            steps[i] / car.control_rate_hz,
            tuple(float(v[i]) for v in first_goal),
            tuple(float(v[i]) for v in last_goal),
            **{k: v[: steps[i], i] for k, v in columns.items()},
        )
        for i in range(count)
    ]


def scores(runs: list[ParkingRun], config: EvolveParkingConfig, time_limit_s: float) -> np.ndarray:
    """One score for every drive. 100 would be a car that stands perfectly in its space at once."""
    first = np.array([run.first_goal for run in runs]).T
    last = np.array([run.last_goal for run in runs]).T
    away = distance_to_goal(tuple(last), config.turn_cost_m)
    if config.curve_m:
        left_over = shortest_way_m(*last, config.curve_m) / shortest_way_m(*first, config.curve_m)
    else:
        left_over = away / distance_to_goal(tuple(first), config.turn_cost_m)
    ends = np.array([run.end for run in runs])
    times = np.array([run.time_s for run in runs])
    points = config.closer * (1 - np.minimum(left_over, 1.0))
    points += config.precise * np.exp(-away / config.precise_m)
    points += (ends == "parked") * (config.parked + config.quick * (1 - times / time_limit_s))
    return points - (ends == "hit") * config.hit_punishment


def score(run: ParkingRun, config: EvolveParkingConfig, time_limit_s: float) -> float:
    return float(scores([run], config, time_limit_s)[0])
