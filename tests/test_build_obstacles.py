import json

import pytest

from car.config import CONFIG_DIR, TrackConfig, load_config
from sim.track import generate_track
from tools.around_test import put_obstacles
from tools.build_obstacles import BESIDE, SETUPS, place_obstacles
from tools.build_replay import OUTPUT, SHOWCASE

TRACK = load_config(TrackConfig, CONFIG_DIR / "track.yaml")


@pytest.mark.parametrize(("seed", "direction"), SHOWCASE)
def test_one_obstacle_on_the_road_and_the_others_beside_it(seed: int, direction: int) -> None:
    track = generate_track(seed, TRACK)
    on_road, *beside = place_obstacles(track, seed, direction)
    assert abs(track.locate(on_road.x_m, on_road.y_m).center_error_m) < 0.01
    assert len(beside) == BESIDE
    for o in beside:
        offset = abs(track.locate(o.x_m, o.y_m).center_error_m)
        assert offset - o.radius_m == pytest.approx(track.road_width_m / 2 + 0.05, abs=0.01)


def test_the_page_shows_obstacles_where_they_stood() -> None:
    saved = json.loads((OUTPUT / "obstacles.json").read_text("utf-8"))
    assert [s["id"] for s in saved["setups"]] == list(SETUPS)
    for setup in saved["setups"]:
        for drive, (seed, direction) in zip(setup["drives"], SHOWCASE, strict=True):
            assert (drive["track"], drive["direction"]) == (seed, direction)
            track = generate_track(seed, TRACK)
            if setup["id"] == "around":
                placed = put_obstacles(track, seed, direction, "room")
            else:
                placed = place_obstacles(track, seed, direction)
            for shown, o in zip(drive["obstacles"], placed, strict=True):
                place = (o.x_m, o.y_m, o.radius_m, o.height_m)
                assert shown == pytest.approx(place, abs=0.001)
