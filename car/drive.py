"""The control loop. It does not know whether the car is simulated or real."""

from collections.abc import Callable

from car.interfaces import Actuator, Camera, Command, DistanceSensor, Frame
from car.policy import Policy
from car.safety import SafetyLayer


def control_step(camera: Camera, actuator: Actuator, policy: Policy) -> tuple[Frame, Command]:
    """Look, decide, act. Called at the control rate."""
    frame = camera.read()
    command = policy(frame)
    actuator.apply(command)
    return frame, command


def safe_control_step(
    camera: Camera,
    sensor: DistanceSensor,
    actuator: Actuator,
    policy: Policy,
    safety: SafetyLayer,
    clock: Callable[[], float],
) -> Command | None:
    """Like `control_step`, but nothing reaches the car without the safety layer's approval.

    Returns the command that was sent, or None if the car was told to stop. `clock` must be
    the same clock that gives the frames their time.
    """
    command = None
    if not safety.stopped:
        try:
            frame = camera.read()
            wanted = policy(frame)
            backwards = safety.looks_backwards(wanted, clock())
            distance = sensor.read(wanted.steering, backwards)
            command = safety.check(wanted, frame.t, distance, clock())
            if command is not None:
                actuator.apply(command)
        except Exception as error:  # whatever went wrong, the car must stop
            safety.stop(f"{type(error).__name__}: {error}")
            command = None
    if command is None:
        actuator.stop()  # repeated every step, in case one message is lost
    return command
