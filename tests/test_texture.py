import numpy as np
import pytest

from car.config import CONFIG_DIR, TrackConfig, load_config
from sim.texture import draw_track, world_to_texture
from sim.track import Track, generate_track

CONFIG = load_config(TrackConfig, CONFIG_DIR / "track.yaml")


@pytest.fixture(scope="module", params=[0, 6, 11])
def track(request: pytest.FixtureRequest) -> Track:
    return generate_track(request.param, CONFIG)


@pytest.fixture(scope="module")
def texture(track: Track) -> np.ndarray:
    return draw_track(track, CONFIG)


def colours_beside_road(track: Track, texture: np.ndarray, offset: float) -> np.ndarray:
    """Texture colours along the whole track at one signed distance from the centre."""
    poses = np.array([track.pose_at(d) for d in np.linspace(0, track.length_m, 400)])
    x, y, heading = poses.T
    points = np.column_stack((x - offset * np.sin(heading), y + offset * np.cos(heading)))
    column, row = np.round(world_to_texture(points, CONFIG)).astype(int).T
    return texture[row, column]


def test_texture_covers_the_world(texture: np.ndarray) -> None:
    assert texture.shape == (1600, 1600, 3)
    assert texture.dtype == np.uint8


def test_world_corners_map_to_texture_corners() -> None:
    corners = np.array([[-4.0, 4.0], [4.0, -4.0]])  # top left, bottom right
    assert world_to_texture(corners, CONFIG) == pytest.approx(
        np.array([[-0.5, -0.5], [1599.5, 1599.5]])
    )


@pytest.mark.parametrize("side", [-1, 1])
def test_edges_are_solid_and_the_same_on_both_sides(
    track: Track, texture: np.ndarray, side: int
) -> None:
    line_centre = CONFIG.road_width_m / 2 - CONFIG.edge_line_width_m / 2
    assert np.all(colours_beside_road(track, texture, side * line_centre) == CONFIG.line_rgb)
    for floor in (0.12, 0.18, 0.27):
        assert np.all(colours_beside_road(track, texture, side * floor) == CONFIG.floor_rgb)


def test_centre_line_is_half_dashes_half_gaps(track: Track, texture: np.ndarray) -> None:
    is_line = np.all(colours_beside_road(track, texture, 0.0) == CONFIG.line_rgb, axis=1)
    assert is_line.mean() == pytest.approx(0.5, abs=0.05)
