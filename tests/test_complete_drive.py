"""The blue line from the road to the lot, and the complete drive that uses it."""

import math
from dataclasses import replace

import numpy as np
import pytest

from car.blue_line import BarPose, BlueLine
from car.config import CONFIG_DIR, BlueLineConfig, ParkingConfig, load_config
from ml.evaluate import nominal_conditions
from ml.one_car import mixed_lot
from sim.site import BAR_AHEAD_M, CLEAR_OF_ROAD_M, WORLD_M, Site, bar_in_lot_m, paint, place_lot
from sim.track import generate_track
from sim.world import World
from tools.complete_test import believed_place, make_site, make_site_world, parking_errors, run

NOMINAL = nominal_conditions()
LINE = load_config(BlueLineConfig, CONFIG_DIR / "blue_line.yaml")
NOTHING = np.zeros((0, 2))


@pytest.fixture(scope="module")
def site() -> Site:
    return make_site(7)


@pytest.fixture(scope="module")
def world(site: Site) -> World:
    ground = replace(NOMINAL.track, world_size_m=WORLD_M)
    return World(
        site.track,
        NOMINAL.car,
        NOMINAL.camera,
        ground,
        paint=lambda texture: paint(texture, site, ground),
    )


def image_at(world: World, site: Site, x: float, y: float, heading: float) -> np.ndarray:
    return world.view(*site.to_world(x, y, heading))


@pytest.mark.parametrize("seed", [3, 4])
def test_the_lot_lies_beside_the_road_and_the_line_leads_to_it(seed: int) -> None:
    lot = mixed_lot(seed, load_config(ParkingConfig, CONFIG_DIR / "parking.yaml"))
    track = generate_track(seed, NOMINAL.track)
    site = place_lot(track, 1, lot)
    for space in lot.spaces:
        box = site.box_in_world(space)
        far = np.linalg.norm(track.centerline - (box.x_m, box.y_m), axis=1).min()
        assert far > track.road_width_m / 2 + CLEAR_OF_ROAD_M
    start, end = site.line
    assert abs(track.locate(*start).center_error_m) == pytest.approx(0.25, abs=0.06)
    assert site.to_lot(*end, 0.0)[:2] == pytest.approx((bar_in_lot_m(lot), 0.0), abs=1e-6)
    x, y, heading = site.to_lot(*site.to_world(0.4, -0.3, 0.2))
    assert (x, y, heading) == pytest.approx((0.4, -0.3, 0.2))


@pytest.mark.parametrize("aside, turned", [(0.0, 0.0), (0.05, 0.1), (-0.05, -0.1)])
def test_it_measures_where_it_stands_before_the_bar(
    world: World, site: Site, aside: float, turned: float
) -> None:
    line = BlueLine(LINE, NOMINAL.camera, NOMINAL.car)
    cos, sin = math.cos(turned), math.sin(turned)
    x, y = site.lot.start[0] - 1.0, aside
    for _ in range(4):  # it sees the line from far away, and then comes nearer to the bar
        for _ in range(6):
            line.command(image_at(world, site, x, y, turned), NOTHING)
        line.moved(0.25, 0.0, 0.0)
        x, y = x + 0.25 * cos, y + 0.25 * sin
    assert believed_place(site, line.bar()) == pytest.approx((x, y, turned), abs=0.02)


def test_the_place_follows_from_the_bar(site: Site) -> None:
    x = bar_in_lot_m(site.lot) - BAR_AHEAD_M
    assert believed_place(site, BarPose(BAR_AHEAD_M, 0.0, 0.0)) == pytest.approx((x, 0.0, 0.0))
    # 10 cm to the left of the line, the bar is 10 cm to the right of the car
    assert believed_place(site, BarPose(0.3, -0.1, 0.0))[1] == pytest.approx(0.1)


def test_a_thing_is_no_line(world: World, site: Site) -> None:
    image = image_at(world, site, site.lot.start[0] - 0.6, 0.0, 0.0)
    line = BlueLine(LINE, NOMINAL.camera, NOMINAL.car)
    assert len(line.blue_places(image, NOTHING)) > LINE.least_points
    # The same blue, but the sensors see something there
    across = np.linspace(-0.4, 0.4, 80)
    wall = np.stack([np.full(80, 0.25), across], axis=1)
    assert len(line.blue_places(image, wall)) == 0
    assert line.command(image, wall) is None


def test_white_lines_are_not_blue(world: World, site: Site) -> None:
    line = BlueLine(LINE, NOMINAL.camera, NOMINAL.car)
    track = site.track
    far = [i * track.length_m / 12 for i in range(12)]
    far = [p for p in far if abs(math.remainder(p - site.exit_m, track.length_m)) > 3.0]
    for progress in far:
        x, y, heading = track.pose_at(progress)
        image = world.view(x, y, heading)
        tinted = np.clip(image * np.array([0.9, 0.95, 1.1]), 0, 255).astype(np.uint8)
        assert len(line.blue_places(tinted, NOTHING)) == 0


def test_the_parking_car_gets_the_conditions_of_this_car() -> None:
    site = make_site(8)
    world = make_site_world(site, 8)
    true, believed = (0.1, 0.02, 0.05), (0.1, 0.0, 0.05)
    errors = parking_errors(site, world, 8, true, believed)
    assert errors.goal[0] == pytest.approx(
        [0.0, 0.02, 0.0]
    )  # the goal is this far beside where it thinks
    assert errors.delay_s[0] == world.conditions.car.command_delay_s


def test_a_complete_drive() -> None:
    drive, parking = run(8)
    assert drive.end == "parked" and parking is not None
    assert drive.passed
    assert drive.smallest_gap_m > 0
    assert drive.bar_error_m < 0.05
