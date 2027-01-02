"""Typed settings, loaded from the YAML files in configs/.

Config files hold angles in degrees, in keys ending in `_deg`. The loader converts
them to radians and stores them in fields ending in `_rad`, so no other code
handles degrees. Missing, unknown or wrongly typed keys raise an error.
"""

import math
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, get_args, get_origin, get_type_hints

import yaml

CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"

Range = tuple[float, float]
Rgb = tuple[int, int, int]


@dataclass(frozen=True)
class CarConfig:
    wheelbase_m: float
    max_steer_rad: float
    steer_lag_s: float
    speed_lag_s: float
    max_speed_mps: float
    max_reverse_mps: float
    command_delay_s: float
    physics_step_s: float
    control_rate_hz: float


@dataclass(frozen=True)
class CameraConfig:
    height_m: float
    forward_offset_m: float
    pitch_down_rad: float
    horizontal_fov_rad: float
    image_width_px: int
    image_height_px: int
    floor_sample_m: float
    background_rgb: Rgb
    crop_top_row: int
    crop_end_row: int
    input_width_px: int
    input_height_px: int


@dataclass(frozen=True)
class TrackConfig:
    base_radius_m: Range
    harmonics: tuple[int, int]
    amplitude_sum: Range
    centerline_points: int
    min_curve_radius_m: float
    min_separation_m: float
    separation_ignore_m: float
    world_size_m: float
    road_width_m: float
    edge_line_width_m: float
    center_line_width_m: float
    center_dash_m: float
    center_gap_m: float
    floor_rgb: Rgb
    line_rgb: Rgb
    texture_px_per_m: int


@dataclass(frozen=True)
class RandomizeConfig:
    camera_height_scale: Range
    camera_pitch_offset_rad: Range
    camera_fov_scale: Range
    extra_command_delay_s: Range
    steer_lag_scale: Range
    steer_offset_rad: Range
    floor_level: Range
    line_level: Range
    background_level: Range
    tint: Range
    brightness: Range
    contrast: Range
    blur_px: Range
    noise: Range
    shadow_count: tuple[int, int]
    shadow_width_m: Range
    shadow_strength: Range


@dataclass(frozen=True)
class DistanceSensorConfig:
    forward_offset_m: float
    max_range_m: float
    beam_rad: float
    rays: int


@dataclass(frozen=True)
class DistanceRingConfig:
    sensors: int
    view_rad: float
    zones: int
    center_forward_m: float
    half_length_m: float
    half_width_m: float
    max_range_m: float
    clearance_m: float
    level_limits_m: tuple[float, float, float, float, float]


@dataclass(frozen=True)
class ParkingConfig:
    space_width_m: tuple[float, float]
    space_length_m: tuple[float, float]
    beside_length_m: tuple[float, float]
    beside_width_m: tuple[float, float]
    slant_rad: tuple[float, float]
    lane_width_m: tuple[float, float]
    occupied: float
    neighbours: int
    start_before_m: tuple[float, float]
    start_aside_m: float
    start_turn_rad: float
    parked_aside_m: float
    parked_turn_rad: float
    parked_angle_rad: float
    parked_speed_mps: float
    parked_time_s: float
    time_limit_s: float


@dataclass(frozen=True)
class SafetyConfig:
    max_speed_mps: float
    max_reverse_mps: float
    max_steering_rate_per_s: float
    margin_m: float
    delay_s: float
    braking_mps2: float
    speed_memory_s: float
    max_frame_age_s: float
    max_invalid_readings: int


@dataclass(frozen=True)
class TrainConfig:
    seed: int
    width: float
    learning_rate: float
    batch_size: int
    mirror_probability: float
    weight_decay: float
    huber_delta: float
    max_epochs: int
    patience: int


@dataclass(frozen=True)
class EvolveConfig:
    seed: int
    population: int
    generations: int
    tracks_per_generation: int
    elites: int
    parents: int
    initial_std: float
    mutation_std: float
    mutation_decay: float
    center_loss: float
    jerk_loss: float
    off_track_punishment: float
    backward_punishment: float


@dataclass(frozen=True)
class BlueLineConfig:
    look_m: float
    bluer: float
    saturation: float
    least_on_line: float
    width_m: float
    least_points: int
    least_length_m: float
    seen_images: int
    filter_share: float
    bar_from_m: float
    bar_half_m: float
    least_bar_points: int
    bar_share: float
    lookahead_m: float
    speed_mps: float
    slow_mps: float
    slower_per_m: float
    stop_before_m: float


@dataclass(frozen=True)
class ParkingGuardConfig:
    margin_m: float
    command_delay_s: float
    speed_scale: float
    filter_share: float
    standing_share: float
    steer_offset_rad: float
    remember_every_m: float
    remember_times: int
    remember_within_m: float
    slowest_mps: float


@dataclass(frozen=True)
class GoAroundConfig:
    look_m: float
    beside_road_m: float
    slow_mps: float
    narrow_mps: float
    together_m: float
    clear_m: float
    edge_m: float
    nearest_edge_m: float
    least_clear_m: float
    middle_cost: float
    change_cost: float
    cost_share: float
    decided_m: float
    behind_m: float
    wait_m: float
    lookahead_m: float
    filter_share: float
    hides_m: float
    hidden_share: float
    jump_m: float
    lost_m: float
    back_out_m: float
    back_m: float
    back_rad: float
    aside_per_m: float
    most_aside_per_m: float
    nose_to_edge_m: float
    nose_more_m: float
    in_line_from_m: float
    in_line_until_m: float
    in_line_m: float
    stuck_s: float
    back_up_m: float
    back_up_mps: float
    tries: int


@dataclass(frozen=True)
class SpaceFinderConfig:
    cell_m: float
    reach_m: float
    certain_m: float
    free_looks: int
    free_share: float
    empty_share: float
    spare_m: float
    most_wrong_m: float
    taken_within_m: float
    end_missed_m: float
    told_m: float
    told_turn_rad: float
    neighbour_m: float
    slanted_m: float
    least_cars: int
    range_m: float


@dataclass(frozen=True)
class ParkingErrorsConfig:
    place_error_m: float
    place_error_turn_rad: float
    sensor_noise_m: float
    delay_s: Range
    steer_lag_scale: Range
    steer_offset_rad: Range
    speed_scale: Range


@dataclass(frozen=True)
class EvolveParkingConfig:
    seed: int
    population: int
    generations: int
    lots_per_generation: int
    hard_lots: int
    hidden: int
    initial_std: float
    difficulty_step: float
    harder_when_parked: float
    turn_cost_m: float
    closer: float
    precise: float
    precise_m: float
    parked: float
    quick: float
    hit_punishment: float
    near_until: float = 0.0
    max_std: float = 0.0  # 0: no limit, as in runs from before this setting
    closer_from_m: float = 0.0
    curve_m: float = 0.0  # runs from before this setting used the straight distance


def load_config[T](config_type: type[T], path: Path) -> T:
    """Read a YAML file into `config_type`, converting degrees to radians."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected 'key: value' settings")

    types = get_type_hints(config_type)
    yaml_keys = {_yaml_key(f.name): f.name for f in fields(config_type)}
    missing = sorted(yaml_keys.keys() - raw.keys())
    unknown = sorted(raw.keys() - yaml_keys.keys(), key=str)
    if missing or unknown:
        raise ValueError(f"{path}: missing keys {missing}, unknown keys {unknown}")

    values = {}
    for key, name in yaml_keys.items():
        value = _check_type(raw[key], types[name], f"{path}: {key}")
        values[name] = _to_radians(value) if key.endswith("_deg") else value
    return config_type(**values)


def _yaml_key(field_name: str) -> str:
    if field_name.endswith("_rad"):
        return field_name.removesuffix("_rad") + "_deg"
    return field_name


def _check_type(value: Any, expected: Any, where: str) -> Any:
    if get_origin(expected) is tuple:
        item_types = get_args(expected)
        if isinstance(value, list) and len(value) == len(item_types):
            return tuple(_check_type(v, t, where) for v, t in zip(value, item_types, strict=True))
    elif expected is float and type(value) in (int, float) and math.isfinite(value):
        return float(value)
    elif expected is int and type(value) is int:
        return value
    raise TypeError(f"{where}: expected {expected}, got {value!r}")


def _to_radians(value: float | tuple[float, ...]) -> float | tuple[float, ...]:
    if isinstance(value, tuple):
        return tuple(math.radians(v) for v in value)
    return math.radians(value)
