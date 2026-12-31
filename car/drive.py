"""The control loop. It does not know whether the car is simulated or real."""

from car.interfaces import Actuator, Camera, Command, Frame
from car.policy import Policy


def control_step(camera: Camera, actuator: Actuator, policy: Policy) -> tuple[Frame, Command]:
    """Look, decide, act. Called at the control rate."""
    frame = camera.read()
    command = policy(frame)
    actuator.apply(command)
    return frame, command
