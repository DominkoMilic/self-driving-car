from collections.abc import Iterator
from pathlib import Path

import pygame
import pytest

from car.interfaces import Command
from ml.dataset import load_run
from tools.play import Game, next_command


@pytest.fixture
def game(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Game]:
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")  # no real window
    yield Game(seed=0, data_dir=tmp_path)
    pygame.quit()


def press(game: Game, key: int) -> None:
    game.handle(pygame.event.Event(pygame.KEYDOWN, key=key))


def release(game: Game, key: int) -> None:
    game.handle(pygame.event.Event(pygame.KEYUP, key=key))


def ticks(game: Game, count: int) -> None:
    for _ in range(count):
        game.tick()


def test_left_key_steers_left_and_returns_to_straight() -> None:
    cmd = Command(0.0, 0.5)
    for _ in range(20):
        cmd = next_command(cmd, {pygame.K_LEFT}, 0.05, 1.2)
    assert cmd == Command(1.0, 0.5)
    for _ in range(20):
        cmd = next_command(cmd, set(), 0.05, 1.2)
    assert cmd == Command(0.0, 0.5)
    assert next_command(cmd, {pygame.K_RIGHT}, 0.05, 1.2).steering < 0


def test_speed_stays_within_limits() -> None:
    fast = slow = Command(0.0, 0.5)
    for _ in range(100):
        fast = next_command(fast, {pygame.K_UP}, 0.05, 1.2)
        slow = next_command(slow, {pygame.K_DOWN}, 0.05, 1.2)
    assert (fast.speed, slow.speed) == (1.2, 0.0)


def test_b_drives_backwards_and_down_stops() -> None:
    command = Command(0.0, 0.3)
    for _ in range(40):
        command = next_command(command, {pygame.K_b}, 0.05, 1.2, 0.5)
    assert command.speed == -0.5
    assert next_command(command, {pygame.K_DOWN}, 0.05, 1.2, 0.5).speed == 0.0


def test_keys_drive_stop_and_reset_the_car(game: Game) -> None:
    press(game, pygame.K_UP)
    press(game, pygame.K_LEFT)
    ticks(game, 20)
    assert game.world.state.speed_mps > 0.3
    assert game.world.heading_error_rad > 0
    release(game, pygame.K_UP)
    press(game, pygame.K_SPACE)
    ticks(game, 40)
    assert game.world.state.speed_mps < 0.01
    press(game, pygame.K_r)
    assert game.world.position.center_error_m == pytest.approx(0.0, abs=1e-6)


def test_new_track_and_quit(game: Game) -> None:
    press(game, pygame.K_n)
    assert game.seed == 1
    press(game, pygame.K_ESCAPE)
    assert not game.running


def test_losing_focus_releases_the_keys(game: Game) -> None:
    press(game, pygame.K_UP)
    game.handle(pygame.event.Event(pygame.WINDOWFOCUSLOST))
    ticks(game, 5)
    assert game.command.speed == 0.0


@pytest.mark.parametrize("end_key", [pygame.K_c, pygame.K_r, pygame.K_n])
def test_recorded_run_loads(game: Game, tmp_path: Path, end_key: int) -> None:
    press(game, pygame.K_UP)
    press(game, pygame.K_c)
    ticks(game, 10)
    press(game, end_key)
    ticks(game, 5)  # not recorded
    [path] = tmp_path.iterdir()
    run = load_run(path)
    assert len(run.rows) == 10
    assert run.meta["track_seed"] == 0
    assert run.rows[9].t == pytest.approx(0.45)
    assert run.image(9).shape == (240, 320, 3)
