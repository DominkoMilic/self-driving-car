"""Different conditions for every run: how the world looks, and how the car is built.

A network trained in one fixed world learns details that a real camera never shows again.
The conditions depend only on the track seed and the direction, so every policy that is
tested gets exactly the same ones.
"""

import math
from dataclasses import dataclass, replace

import cv2
import numpy as np

from car.config import CameraConfig, CarConfig, RandomizeConfig, Range, Rgb, TrackConfig

MIDDLE_GREY = 128.0
BLUR_MARGIN_PX = 6  # more than the blur can reach


@dataclass(frozen=True)
class Shadow:
    """A dark stripe across the floor, like the shadow of a pole or a wall."""

    x_m: float
    y_m: float
    angle_rad: float
    width_m: float
    strength: float


@dataclass(frozen=True)
class Effects:
    """What the configs cannot describe. The default changes nothing."""

    steering_offset: float = 0.0  # in units of full lock, like a steering command
    brightness: float = 0.0
    contrast: float = 1.0
    blur_px: float = 0.0
    noise: float = 0.0
    noise_seed: int = 0
    shadows: tuple[Shadow, ...] = ()


@dataclass(frozen=True)
class Conditions:
    car: CarConfig
    camera: CameraConfig
    track: TrackConfig
    effects: Effects = Effects()


def randomize(
    nominal: Conditions, ranges: RandomizeConfig, seed: int, direction: int
) -> Conditions:
    """Choose the conditions of one run."""
    rng = np.random.default_rng([seed, direction + 1, 2])

    def pick(limits: Range) -> float:
        return float(rng.uniform(*limits))

    def colour(limits: Range) -> Rgb:
        level = pick(limits)
        r, g, b = (round(min(max(level + pick(ranges.tint), 0.0), 255.0)) for _ in range(3))
        return r, g, b

    car = replace(
        nominal.car,
        steer_lag_s=nominal.car.steer_lag_s * pick(ranges.steer_lag_scale),
        command_delay_s=nominal.car.command_delay_s + pick(ranges.extra_command_delay_s),
    )
    camera = replace(
        nominal.camera,
        height_m=nominal.camera.height_m * pick(ranges.camera_height_scale),
        pitch_down_rad=nominal.camera.pitch_down_rad + pick(ranges.camera_pitch_offset_rad),
        horizontal_fov_rad=nominal.camera.horizontal_fov_rad * pick(ranges.camera_fov_scale),
        background_rgb=colour(ranges.background_level),
    )
    track = replace(
        nominal.track, floor_rgb=colour(ranges.floor_level), line_rgb=colour(ranges.line_level)
    )
    half_world = nominal.track.world_size_m / 2
    low, high = ranges.shadow_count
    shadows = tuple(
        Shadow(
            x_m=pick((-half_world, half_world)),
            y_m=pick((-half_world, half_world)),
            angle_rad=pick((0.0, math.pi)),
            width_m=pick(ranges.shadow_width_m),
            strength=pick(ranges.shadow_strength),
        )
        for _ in range(rng.integers(low, high + 1))
    )
    effects = Effects(
        steering_offset=pick(ranges.steer_offset_rad) / nominal.car.max_steer_rad,
        brightness=pick(ranges.brightness),
        contrast=pick(ranges.contrast),
        blur_px=pick(ranges.blur_px),
        noise=pick(ranges.noise),
        noise_seed=seed,
        shadows=shadows,
    )
    return Conditions(car, camera, track, effects)


def draw_shadows(texture: np.ndarray, shadows: tuple[Shadow, ...], config: TrackConfig) -> None:
    """Darken stripes of the floor texture, in place. The edges are soft over about 5 cm."""
    if not shadows:
        return
    across = (np.arange(len(texture)) + 0.5) / config.texture_px_per_m - config.world_size_m / 2
    x, y = across[None, :].astype(np.float32), -across[:, None].astype(np.float32)
    light = np.ones(texture.shape[:2], dtype=np.float32)
    for s in shadows:
        distance = np.abs((x - s.x_m) * math.sin(s.angle_rad) - (y - s.y_m) * math.cos(s.angle_rad))
        inside = np.clip((s.width_m / 2 - distance) / 0.05 + 0.5, 0.0, 1.0)
        light *= 1.0 - s.strength * inside
    texture[:] = np.round(texture * light[..., None])


class ImageEffects:
    """Blur, exposure and noise of the camera."""

    def __init__(self, effects: Effects, height: int, width: int) -> None:
        self._effects = effects
        self._size = (height, width)
        self._rng = np.random.default_rng([effects.noise_seed, 3])
        # Random numbers are slow, so each image uses another part of one large noise field.
        field = self._rng.normal(0.0, effects.noise, (2 * height, 2 * width, 3))
        self._noise = field.astype(np.float32)

    def apply(self, image: np.ndarray) -> np.ndarray:
        e = self._effects
        if e.blur_px > 0.1:
            image = cv2.GaussianBlur(image, (0, 0), e.blur_px)
        result = (image.astype(np.float32) - MIDDLE_GREY) * e.contrast + MIDDLE_GREY + e.brightness
        if e.noise > 0:
            (height, width), (top, left) = self._size, self._rng.integers(0, self._size)
            result += self._noise[top : top + height, left : left + width]
        return np.clip(np.round(result), 0, 255).astype(np.uint8)
