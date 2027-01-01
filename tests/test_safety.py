import dataclasses
import math

import numpy as np
import pytest

from car.config import CONFIG_DIR, CarConfig, RandomizeConfig, SafetyConfig, load_config
from car.drive import safe_control_step
from car.interfaces import Command, Frame
from car.safety import SafetyLayer

CONFIG = load_config(SafetyConfig, CONFIG_DIR / "safety.yaml")
PERIOD_S = 0.05
FAR_M = 5.0
STRAIGHT = Command(0.0, 1.0)


def layer() -> SafetyLayer:
    return SafetyLayer(CONFIG, PERIOD_S)


def check(
    safety: SafetyLayer, command: Command = STRAIGHT, age: float = 0.0, distance=FAR_M, now=10.0
) -> Command | None:
    return safety.check(command, now - age, distance, now)


def test_normal_command_passes_unchanged() -> None:
    assert check(layer(), Command(0.2, 0.9)) == Command(0.2, 0.9)


@pytest.mark.parametrize("sign", [1, -1])
def test_steering_is_limited(sign: int) -> None:
    safety = layer()
    for _ in range(10):
        command = check(safety, Command(3.0 * sign, 1.0))
    assert command.steering == sign


@pytest.mark.parametrize("sign", [1, -1])
def test_steering_rate_is_limited(sign: int) -> None:
    safety = layer()
    step = CONFIG.max_steering_rate_per_s * PERIOD_S
    assert check(safety, Command(sign, 1.0)).steering == pytest.approx(step * sign)
    assert check(safety, Command(-sign, 1.0)).steering == pytest.approx(0.0)


def test_speed_is_limited() -> None:
    assert check(layer(), Command(0.0, 9.0)).speed == CONFIG.max_speed_mps
    assert check(layer(), Command(0.0, -1.0)).speed == 0.0


@pytest.mark.parametrize("speed", [0.6, 1.2])
def test_stops_for_an_obstacle_closer_than_the_formula(speed: float) -> None:
    c = CONFIG
    needed = c.margin_m + speed * c.delay_s + speed**2 / (2 * c.braking_mps2)
    command = Command(0.0, speed)
    assert check(layer(), command, distance=needed + 0.001) == command
    safety = layer()
    assert check(safety, command, distance=needed - 0.001) is None
    assert "obstacle" in safety.stop_reason


def test_obstacle_rule_remembers_recent_higher_speed() -> None:
    """Right after slowing down the car is still fast."""
    distance = 0.5  # enough for 0.6 m/s, not for 1.2 m/s
    assert check(layer(), Command(0.0, 0.6), distance=distance) is not None
    safety = layer()
    check(safety, Command(0.0, 1.2), now=10.0)
    assert check(safety, Command(0.0, 0.6), distance=distance, now=10.1) is None


def test_stops_when_the_frame_is_too_old() -> None:
    assert check(layer(), age=0.19) is not None
    for age in (0.21, -0.1, math.nan):
        safety = layer()
        assert check(safety, age=age) is None
        assert "frame" in safety.stop_reason


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_stops_on_an_invalid_command(bad: float) -> None:
    for command in (Command(bad, 1.0), Command(0.0, bad)):
        safety = layer()
        assert check(safety, command) is None
        assert "invalid command" in safety.stop_reason


@pytest.mark.parametrize("bad", [None, math.nan, math.inf, -0.1])
def test_stops_on_repeated_invalid_sensor_readings(bad: float | None) -> None:
    safety = layer()
    check(safety)
    for _ in range(CONFIG.max_invalid_readings - 1):
        assert check(safety, distance=bad) is not None
    assert check(safety) is not None  # one good reading starts the count again
    for _ in range(CONFIG.max_invalid_readings - 1):
        assert check(safety, distance=bad) is not None
    assert check(safety, distance=bad) is None
    assert "invalid distance" in safety.stop_reason


def test_does_not_drive_before_the_first_valid_distance() -> None:
    assert check(layer(), distance=None).speed == 0.0


def test_stays_stopped_until_reset() -> None:
    safety = layer()
    check(safety, distance=0.0)
    reason = safety.stop_reason
    for i in range(100):
        assert check(safety, now=11.0 + i) is None
    safety.stop("something else")
    assert safety.stop_reason == reason
    safety.reset()
    assert check(safety, now=200.0) == STRAIGHT


def test_configured_delay_covers_the_simulated_worst_case() -> None:
    car = load_config(CarConfig, CONFIG_DIR / "car.yaml")
    ranges = load_config(RandomizeConfig, CONFIG_DIR / "randomize.yaml")
    worst = 1 / car.control_rate_hz + car.command_delay_s + ranges.extra_command_delay_s[1]
    assert CONFIG.delay_s >= worst - 1e-9
    # The simulated car needs speed * lag to stop. The formula, margin included, must cover it.
    safety = layer()
    for speed in np.linspace(0.0, car.max_speed_mps, 50):
        assert safety.stopping_distance_m(speed) > speed * (worst + car.speed_lag_s) + 0.05


class FakeCar:
    """Camera, sensor, actuator and clock. Set `fail` to the part that should break."""

    def __init__(self, fail: str | None = None) -> None:
        self.fail = fail
        self.sent: list[Command | str] = []

    def _maybe_fail(self, part: str) -> None:
        if self.fail == part:
            raise OSError(f"{part} is broken")

    def read_frame(self) -> Frame:
        self._maybe_fail("camera")
        return Frame(np.zeros((2, 2, 3), dtype=np.uint8), t=1.0)

    def read_distance(self, steering: float) -> float:
        self._maybe_fail("sensor")
        return FAR_M

    def policy(self, frame: Frame) -> Command:
        self._maybe_fail("policy")
        return STRAIGHT

    def apply(self, command: Command) -> None:
        self._maybe_fail("actuator")
        self.sent.append(command)

    def stop(self) -> None:
        self.sent.append("stop")


@dataclasses.dataclass
class Reader:
    read: object


def control(car: FakeCar, safety: SafetyLayer) -> Command | None:
    camera, sensor = Reader(car.read_frame), Reader(car.read_distance)
    return safe_control_step(camera, sensor, car, car.policy, safety, clock=lambda: 1.05)


def test_control_step_sends_the_checked_command() -> None:
    car = FakeCar()
    assert control(car, layer()) == STRAIGHT
    assert car.sent == [STRAIGHT]


@pytest.mark.parametrize("part", ["camera", "sensor", "policy", "actuator"])
def test_an_exception_stops_the_car_and_it_stays_stopped(part: str) -> None:
    car, safety = FakeCar(part), layer()
    assert control(car, safety) is None
    assert f"{part} is broken" in safety.stop_reason
    car.fail = None  # working again, but nobody has reset the safety layer
    assert control(car, safety) is None
    assert car.sent == ["stop", "stop"]
