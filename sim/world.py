"""One simulated car on one track. Implements the Camera and Actuator interfaces."""

import math
from collections import deque
from collections.abc import Callable

import numpy as np

from car.config import CameraConfig, CarConfig, TrackConfig
from car.interfaces import Command, Frame
from sim.camera import FloorCamera
from sim.laps import LapCounter
from sim.obstacles import Obstacle, draw_obstacles
from sim.physics import CarState, step
from sim.randomize import BLUR_MARGIN_PX, Conditions, Effects, ImageEffects, draw_shadows
from sim.texture import draw_track
from sim.track import Track, TrackPosition


class World:
    """Time moves only when `advance` is called, so a run never depends on computer speed."""

    def __init__(
        self,
        track: Track,
        car: CarConfig,
        camera: CameraConfig,
        track_config: TrackConfig,
        *,
        network_rows_only: bool = False,
        effects: Effects | None = None,
        paint: Callable[[np.ndarray], None] | None = None,
    ) -> None:
        """`paint` can draw more on the floor, seen from above."""
        self.track = track
        self.conditions = Conditions(car, camera, track_config, effects or Effects())
        self.texture = draw_track(track, track_config)
        if paint:
            paint(self.texture)
        self.obstacles: list[Obstacle] = []
        self._image_effects = None
        self._steering_offset = 0.0
        if effects is not None:
            draw_shadows(self.texture, effects.shadows, track_config)
            size = (camera.image_height_px, camera.image_width_px)
            self._image_effects = ImageEffects(effects, *size)
            self._steering_offset = effects.steering_offset
        self._car = car
        self._camera_config = camera
        self._camera = FloorCamera(
            camera,
            track_config,
            network_rows_only=network_rows_only,
            margin_px=0 if effects is None else BLUR_MARGIN_PX,
        )
        self._delay_steps = round(car.command_delay_s / car.physics_step_s)
        self.reset()

    def reset(
        self,
        progress_m: float = 0.0,
        left_m: float = 0.0,
        turn_left_rad: float = 0.0,
        direction: int = 1,
    ) -> None:
        """Place a stationary car on the track, optionally off centre or turned.

        `direction` is 1 to face counter-clockwise, the way tracks are drawn, or -1 to
        face the other way. `left_m` and `turn_left_rad` are relative to that facing.
        """
        x, y, road_heading = self.track.pose_at(progress_m)
        heading = road_heading + (math.pi if direction == -1 else 0.0)
        self.state = CarState(
            x_m=x - left_m * math.sin(heading),
            y_m=y + left_m * math.cos(heading),
            heading_rad=heading + turn_left_rad,
        )
        self.direction = direction
        self.position = self._locate()
        self.laps = LapCounter(self.track.length_m, self.position.progress_m, direction)
        self._steps = 0
        self._active = Command(steering=0.0, speed=0.0)
        self._latest = self._active
        self._waiting: deque[tuple[int, Command]] = deque()  # step when due, command

    @property
    def control_period_s(self) -> float:
        return 1 / self._car.control_rate_hz

    @property
    def time_s(self) -> float:
        return self._steps * self._car.physics_step_s

    @property
    def center_error_m(self) -> float:
        """Distance from the centre line. Positive = left of it, in the driving direction."""
        return self.position.center_error_m * self.direction

    @property
    def heading_error_rad(self) -> float:
        """Car heading minus driving direction, from -pi to pi. Positive = turned left."""
        road_heading = self.position.road_heading_rad + (math.pi if self.direction == -1 else 0.0)
        difference = self.state.heading_rad - road_heading
        return (difference + math.pi) % (2 * math.pi) - math.pi

    @property
    def off_track(self) -> bool:
        return abs(self.position.center_error_m) > self.track.road_width_m / 2

    def read(self) -> Frame:
        """Take a camera image at the current moment."""
        s = self.state
        return Frame(image=self.view(s.x_m, s.y_m, s.heading_rad), t=self.time_s)

    def view(self, x: float, y: float, heading: float) -> np.ndarray:
        """The camera image from any place, as RGB."""
        image = self._camera.render(self.texture, x, y, heading)
        draw_obstacles(image, self.obstacles, self._camera_config, x, y, heading)
        return image if self._image_effects is None else self._image_effects.apply(image)

    def apply(self, cmd: Command) -> None:
        """Send a command. It takes effect after the configured delay."""
        self._latest = cmd
        self._waiting.append((self._steps + self._delay_steps, cmd))

    def stop(self) -> None:
        """Ask for zero speed and hold the steering, so the car does not swerve."""
        self.apply(Command(steering=self._latest.steering, speed=0.0))

    def advance(self, duration_s: float) -> None:
        """Move the simulation forward."""
        for _ in range(round(duration_s / self._car.physics_step_s)):
            while self._waiting and self._waiting[0][0] <= self._steps:
                self._active = self._waiting.popleft()[1]
            turned = Command(self._active.steering + self._steering_offset, self._active.speed)
            self.state = step(self.state, turned, self._car)
            self._steps += 1
        self.position = self._locate()
        self.laps.update(self.position.progress_m)

    def _locate(self) -> TrackPosition:
        return self.track.locate(self.state.x_m, self.state.y_m)
