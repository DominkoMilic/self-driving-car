import math

import cv2
import numpy as np
import pytest

from car.camera_geometry import floor_points
from car.config import CONFIG_DIR, CameraConfig, TrackConfig, load_config
from car.preprocess import preprocess
from sim.camera import FloorCamera
from sim.texture import draw_track, world_to_texture
from sim.track import generate_track

CAMERA = load_config(CameraConfig, CONFIG_DIR / "camera.yaml")
TRACK = load_config(TrackConfig, CONFIG_DIR / "track.yaml")
POSES = [(0.0, 0.0, 0.0), (1.2, -0.7, 2.0), (-0.5, 0.9, -1.1)]
# Forward and left distance from the rear axle, in metres
MARKERS = [(0.35, 0.0), (0.45, 0.12), (0.45, -0.12), (0.7, 0.3), (1.0, -0.5), (1.5, 0.2), (2.0, 0)]


def plain_floor() -> np.ndarray:
    size = round(TRACK.world_size_m * TRACK.texture_px_per_m)
    return np.full((size, size, 3), TRACK.floor_rgb, dtype=np.uint8)


def view_of_marker(forward: float, left: float, pose: tuple[float, float, float]) -> np.ndarray:
    """Render a red dot at a position given in the car frame."""
    x, y, heading = pose
    marker = np.array(
        [
            x + forward * math.cos(heading) - left * math.sin(heading),
            y + forward * math.sin(heading) + left * math.cos(heading),
        ]
    )
    texture = plain_floor()
    radius = 2 + round(5 * forward)  # larger when far away, so it stays visible
    # Drawn at 1/16 pixel precision: close up, one texture pixel is over 3 image pixels.
    centre = np.round(world_to_texture(marker, TRACK) * 16).astype(int).tolist()
    cv2.circle(texture, centre, radius * 16, (255, 0, 0), -1, cv2.LINE_AA, shift=4)
    return FloorCamera(CAMERA, TRACK).render(texture, x, y, heading)


def marker_position(image: np.ndarray) -> tuple[float, float]:
    """Column and row of the red dot's centre."""
    weight = np.clip(image[..., 0].astype(float) - image[..., 2] - 40, 0, None)
    weight[: CAMERA.crop_top_row] = 0
    assert weight.sum() > 0, "marker is not visible"
    rows, columns = np.indices(weight.shape)
    return (columns * weight).sum() / weight.sum(), (rows * weight).sum() / weight.sum()


def expected_position(forward: float, left: float) -> tuple[float, float]:
    """Project with angles instead of the renderer's ray vectors."""
    ahead = forward - CAMERA.forward_offset_m
    focal = (CAMERA.image_width_px / 2) / math.tan(CAMERA.horizontal_fov_rad / 2)
    angle_below_axis = math.atan2(CAMERA.height_m, ahead) - CAMERA.pitch_down_rad
    depth = math.hypot(ahead, CAMERA.height_m) * math.cos(angle_below_axis)
    column = (CAMERA.image_width_px - 1) / 2 - focal * left / depth
    row = (CAMERA.image_height_px - 1) / 2 + focal * math.tan(angle_below_axis)
    return column, row


@pytest.mark.parametrize("pose", POSES)
@pytest.mark.parametrize("marker", MARKERS)
def test_marker_appears_where_calculated(
    marker: tuple[float, float], pose: tuple[float, float, float]
) -> None:
    column, row = marker_position(view_of_marker(*marker, pose))
    expected_column, expected_row = expected_position(*marker)
    assert math.hypot(column - expected_column, row - expected_row) < 2.0


@pytest.mark.parametrize("pose", POSES)
def test_marker_on_the_left_appears_on_the_left(pose: tuple[float, float, float]) -> None:
    middle = CAMERA.image_width_px / 2
    assert marker_position(view_of_marker(0.6, 0.15, pose))[0] < middle
    assert marker_position(view_of_marker(0.6, -0.15, pose))[0] > middle


def test_mirrored_world_gives_mirrored_image() -> None:
    texture = draw_track(generate_track(0, TRACK), TRACK)
    camera = FloorCamera(CAMERA, TRACK)
    image = camera.render(texture, 2.4, -0.5, 1.4)
    mirrored = camera.render(texture[::-1].copy(), 2.4, 0.5, -1.4)
    difference = np.abs(image[:, ::-1].astype(int) - mirrored)
    assert len(np.unique(image)) > 10  # the view contains markings
    assert difference.mean() < 0.5


def test_background_above_horizon_and_floor_outside_the_world() -> None:
    texture = np.full_like(plain_floor(), 255)
    image = FloorCamera(CAMERA, TRACK).render(texture, 3.9, 0.0, 0.0)  # facing out of the world
    assert image.shape == (240, 320, 3) and image.dtype == np.uint8
    # The horizon crosses row 71, which therefore mixes both colours.
    assert np.all(image[:70] == CAMERA.background_rgb)
    assert np.all(image[72:200] == TRACK.floor_rgb)


def test_horizon_and_visible_range_match_the_plan() -> None:
    points, above_horizon = floor_points(CAMERA, np.arange(CAMERA.image_height_px))
    distance = points[:, 160, 0] - CAMERA.forward_offset_m
    assert np.flatnonzero(~above_horizon)[0] == 71
    assert distance[CAMERA.crop_end_row - 1] == pytest.approx(0.12, abs=0.01)
    assert 4.0 < distance[CAMERA.crop_top_row] < 4.7


@pytest.mark.parametrize("distance", [1.0, 1.5, 2.0, 2.5, 3.0, 3.5])
def test_distant_solid_line_has_no_holes(distance: float) -> None:
    texture = plain_floor()
    column = round(world_to_texture(np.array([distance, 0.0]), TRACK)[0])
    texture[:, column - 5 : column + 5] = 255  # a 0.05 m line straight across the view
    image = FloorCamera(CAMERA, TRACK).render(texture, 0.0, 0.0, 0.05)
    assert np.all(image[72:, 20:300].max(axis=0) > np.array(TRACK.floor_rgb) + 10)


def test_network_rows_only_gives_the_network_the_same_image() -> None:
    texture = draw_track(generate_track(0, TRACK), TRACK)
    full = FloorCamera(CAMERA, TRACK).render(texture, 2.4, -0.5, 1.4)
    fast = FloorCamera(CAMERA, TRACK, network_rows_only=True).render(texture, 2.4, -0.5, 1.4)
    assert np.array_equal(preprocess(fast, CAMERA), preprocess(full, CAMERA))
    assert not np.any(fast[: CAMERA.crop_top_row])
