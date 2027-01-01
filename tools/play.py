"""Drive the simulated car with the keyboard.

Usage: uv run python -m tools.play [--seed 0]

Arrow keys: left/right steer, up speeds up, down slows down (speed is held when released)
B: drive backwards, until down or up is pressed
Space: stop    R: back to the start    N: next track    C: start/stop recording    Esc: quit
"""

import argparse
import time
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import pygame

from car.config import CONFIG_DIR, CameraConfig, CarConfig, TrackConfig, load_config
from car.interfaces import Command, Frame
from ml.dataset import RunRecorder
from sim.texture import world_to_texture
from sim.track import generate_track
from sim.world import World

# Keys are on or off, so steering and speed move gradually towards what is pressed.
STEER_RATE = 3.0  # per second, while a key is held
STEER_RETURN_RATE = 5.0  # per second, back to straight
SPEED_UP_RATE = 0.6  # m/s per second
SLOW_DOWN_RATE = 1.2

VIEW_HEIGHT = 480
CAMERA_VIEW_WIDTH = 640
STATUS_HEIGHT = 90
WINDOW_SIZE = (CAMERA_VIEW_WIDTH + VIEW_HEIGHT, VIEW_HEIGHT + STATUS_HEIGHT)
WHITE, GREY, RED = (235, 235, 235), (150, 150, 150), (255, 70, 60)


def next_command(
    cmd: Command, held: set[int], dt: float, max_speed: float, max_reverse: float = 0.0
) -> Command:
    """Move the command towards what the held keys ask for."""
    direction = (pygame.K_LEFT in held) - (pygame.K_RIGHT in held)  # positive = left
    turning_back = direction * cmd.steering <= 0  # released, or reversing direction
    rate = STEER_RETURN_RATE if turning_back else STEER_RATE
    change = min(max(direction - cmd.steering, -rate * dt), rate * dt)

    speed = cmd.speed
    if pygame.K_UP in held:
        speed += SPEED_UP_RATE * dt
    if pygame.K_DOWN in held:
        speed = max(speed - SLOW_DOWN_RATE * dt, 0.0)
    if pygame.K_b in held:
        speed = max(speed - SLOW_DOWN_RATE * dt, -max_reverse)
    return Command(steering=cmd.steering + change, speed=min(speed, max_speed))


class Game:
    """The window and everything the keys control."""

    def __init__(self, seed: int, data_dir: Path) -> None:
        self._car = load_config(CarConfig, CONFIG_DIR / "car.yaml")
        self._camera = load_config(CameraConfig, CONFIG_DIR / "camera.yaml")
        self._track_config = load_config(TrackConfig, CONFIG_DIR / "track.yaml")
        self._data_dir = data_dir
        self.period_s = 1 / self._car.control_rate_hz

        pygame.display.init()
        pygame.font.init()
        pygame.display.set_caption("RC car simulator")
        self.screen = pygame.display.set_mode(WINDOW_SIZE)
        self._font = pygame.font.Font(None, 28)

        self.running = True
        self.recorder: RunRecorder | None = None
        self._message = (
            "Arrows drive   B backwards   Space stop   R reset   N new track   C record   Esc quit"
        )
        self._held: set[int] = set()
        self.load_track(seed)

    def load_track(self, seed: int) -> None:
        self.seed = seed
        track = generate_track(seed, self._track_config)
        self.world = World(track, self._car, self._camera, self._track_config)
        size = (VIEW_HEIGHT, VIEW_HEIGHT)
        small = cv2.resize(self.world.texture, size, interpolation=cv2.INTER_AREA)
        self._map = to_surface(small)
        self.reset()

    def reset(self) -> None:
        """Back to the start. A recording ends here, because a run must be continuous."""
        self.stop_recording()
        self.world.reset()
        self.command = Command(steering=0.0, speed=0.0)

    def handle(self, event: pygame.event.Event) -> None:
        if event.type == pygame.QUIT:
            self.running = False
        elif event.type == pygame.KEYUP:
            self._held.discard(event.key)
        elif event.type == pygame.WINDOWFOCUSLOST:
            self._held.clear()  # key releases are not seen while another window is active
        elif event.type == pygame.KEYDOWN:
            self._held.add(event.key)
            if event.key == pygame.K_ESCAPE:
                self.running = False
            elif event.key == pygame.K_r:
                self.reset()
            elif event.key == pygame.K_n:
                self.stop_recording()
                self.load_track(self.seed + 1)
            elif event.key == pygame.K_c:
                if self.recorder is None:
                    self.start_recording()
                else:
                    self.stop_recording()

    def tick(self) -> None:
        """One control step: look, decide, record, act, draw."""
        frame = self.world.read()
        self.command = next_command(
            self.command,
            self._held,
            self.period_s,
            self._car.max_speed_mps,
            self._car.max_reverse_mps,
        )
        if pygame.K_SPACE in self._held:
            self.command = Command(steering=self.command.steering, speed=0.0)
        if self.recorder is not None:
            self.recorder.add(
                frame.image,
                t=frame.t,
                steering_label=self.command.steering,
                steering_applied=self.command.steering,
                speed=self.world.state.speed_mps,
                center_error=self.world.center_error_m,
                heading_error=self.world.heading_error_rad,
            )
        self.draw(frame)
        self.world.apply(self.command)
        self.world.advance(self.period_s)

    def start_recording(self) -> None:
        run_id = f"{time.strftime('%Y%m%d-%H%M%S')}-{time.time_ns() % 1_000_000:06d}"
        meta = {
            "source": "manual",
            "track_seed": self.seed,
            "direction": "counter-clockwise",
            "config": {
                "car": asdict(self._car),
                "camera": asdict(self._camera),
                "track": asdict(self._track_config),
            },
        }
        self.recorder = RunRecorder(self._data_dir / run_id, meta)

    def stop_recording(self) -> None:
        if self.recorder is not None:
            self.recorder.close()
            self._message = f"Saved {self.recorder.frame_count} frames to {self.recorder.path}"
            print(self._message)
            self.recorder = None

    def draw(self, frame: Frame) -> None:
        self.screen.fill((25, 25, 25))
        view = to_surface(frame.image)
        self.screen.blit(pygame.transform.scale(view, (CAMERA_VIEW_WIDTH, VIEW_HEIGHT)), (0, 0))
        self.screen.blit(self._map, (CAMERA_VIEW_WIDTH, 0))
        self._draw_car()

        world = self.world
        error = world.center_error_m
        side = "left" if error > 0 else "right"
        status = (
            f"Speed {world.state.speed_mps:.2f} m/s (target {self.command.speed:.2f})    "
            f"{abs(error):.2f} m {side} of centre    "
            f"Steering {self.command.steering:+.2f}    "
            f"Laps {world.laps.laps}    Track {self.seed}"
        )
        self._text(status, (12, VIEW_HEIGHT + 14), WHITE)
        self._text(self._message, (12, VIEW_HEIGHT + 52), GREY)
        if world.off_track:
            self._text("OFF TRACK - press R", (12, 12), RED)
        if self.recorder is not None:
            text = f"RECORDING {self.recorder.frame_count}"
            self._text(text, (CAMERA_VIEW_WIDTH - 200, 12), RED)
        pygame.display.flip()

    def _draw_car(self) -> None:
        """Draw a triangle that points where the car points. Larger than the real car."""
        s = self.world.state
        shape = np.array([[0.30, 0.0], [-0.12, 0.13], [-0.12, -0.13]])  # forward, left
        cos, sin = np.cos(s.heading_rad), np.sin(s.heading_rad)
        corners = shape @ np.array([[cos, sin], [-sin, cos]]) + (s.x_m, s.y_m)
        pixels = world_to_texture(corners, self._track_config)
        pixels *= VIEW_HEIGHT / len(self.world.texture)
        pygame.draw.polygon(self.screen, RED, (pixels + (CAMERA_VIEW_WIDTH, 0)).tolist())

    def _text(self, text: str, position: tuple[int, int], colour: tuple[int, int, int]) -> None:
        self.screen.blit(self._font.render(text, True, colour), position)


def to_surface(image: np.ndarray) -> pygame.Surface:
    height, width = image.shape[:2]
    return pygame.image.frombuffer(image.tobytes(), (width, height), "RGB")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--seed", type=int, default=0, help="first track")
    parser.add_argument("--data-dir", type=Path, default=Path("data/manual"))
    args = parser.parse_args()

    game = Game(args.seed, args.data_dir)
    clock = pygame.time.Clock()
    try:
        while game.running:
            for event in pygame.event.get():
                game.handle(event)
            game.tick()
            clock.tick(1 / game.period_s)
    finally:
        game.stop_recording()
        pygame.quit()


if __name__ == "__main__":
    main()
