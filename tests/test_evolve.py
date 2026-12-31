import dataclasses
import gzip
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from car.config import CONFIG_DIR, EvolveConfig, load_config
from ml import evolve as evolution
from ml.dataset import SEED_RANGES
from ml.evaluate import Drive
from ml.evolve import check, evolve, first_population, model_from, next_population, score
from ml.model import TinyNet, load_model

CONFIG = load_config(EvolveConfig, CONFIG_DIR / "evolve.yaml")
ROAD_WIDTH_M = 0.5


def example(
    distance: float,
    error: float = 0.0,
    change: float = 0.0,
    end: str = "off track",
    back: float = 0,
) -> Drive:
    steering = [0.0, change] * 10
    n = len(steering)
    zeros = [0.0] * n
    return Drive(
        seed=1,
        direction=1,
        end=end,
        laps=int(end == "finished"),
        distance_m=distance,
        backward_m=back,
        track_length_m=10.0,
        x=zeros,
        y=zeros,
        heading=zeros,
        steering=steering,
        speed=zeros,
        center_error=[error] * n,
    )


def points(d: Drive) -> float:
    return score(d, CONFIG, ROAD_WIDTH_M)


def test_a_perfect_lap_scores_100() -> None:
    assert points(example(10.0, end="finished")) == pytest.approx(100.0)


def test_each_kind_of_bad_driving_costs_points() -> None:
    good = points(example(10.0, end="finished"))
    assert points(example(10.0, error=0.1, end="finished")) < good
    assert points(example(10.0, change=0.1, end="finished")) < good
    assert points(example(10.0, back=1.0, end="finished")) < good
    assert points(example(9.9)) < good - 9  # left the road just before the end


def test_smoother_steering_always_scores_higher() -> None:
    changes = (2.0, 1.0, 0.6, 0.3, 0.1, 0.03, 0.01)
    scores = [points(example(10.0, change=c, end="finished")) for c in changes]
    assert all(b - a > 1 for a, b in zip(scores, scores[1:], strict=False))


def test_driving_further_always_pays_even_when_driving_badly() -> None:
    """Otherwise evolution would learn to crash early."""
    worst = {"error": ROAD_WIDTH_M / 2, "change": 2.0}
    scores = [points(example(d, **worst)) for d in (0.0, 1.0, 5.0, 9.0)]
    assert scores == sorted(scores) and scores[0] < scores[1]
    with pytest.raises(ValueError, match="crashing early"):
        check(dataclasses.replace(CONFIG, center_loss=0.6, jerk_loss=0.5))


def test_best_cars_survive_and_only_good_cars_have_children() -> None:
    population = first_population(CONFIG)
    scores = np.random.default_rng(3).normal(size=CONFIG.population)
    ranking = np.argsort(-scores)
    children, parents = next_population(population, scores, 1, CONFIG)
    assert children.shape == population.shape
    assert np.array_equal(children[: CONFIG.elites], population[ranking[: CONFIG.elites]])
    good = set(ranking[: CONFIG.parents].tolist())
    assert all(set(p) <= good for p in parents)
    assert all(len(p) == 2 for p in parents[CONFIG.elites :])


def test_children_mix_their_parents() -> None:
    config = dataclasses.replace(CONFIG, mutation_std=0.0)
    population = first_population(config)
    scores = np.arange(config.population, dtype=float)
    children, parents = next_population(population, scores, 1, config)
    a, b = (population[p] for p in parents[-1])
    share_from_a = np.mean(children[-1] == a)
    assert np.all((children[-1] == a) | (children[-1] == b))
    assert 0.4 < share_from_a < 0.6


def test_tracks_change_and_are_training_tracks() -> None:
    first, second = evolution.tracks_for(0, CONFIG), evolution.tracks_for(1, CONFIG)
    assert first != second
    assert {direction for _, direction in first} == {1, -1}
    assert all(seed in SEED_RANGES["train"] for seed, _ in first + second)


def test_network_ignores_brightness_and_keeps_its_weights(tmp_path: Path) -> None:
    weights = first_population(CONFIG)[0]
    model = model_from(weights)
    assert isinstance(model, TinyNet)
    images = torch.randint(0, 100, (2, 3, 66, 200), dtype=torch.uint8)
    assert torch.allclose(model(images), model(images + 50), atol=1e-4)
    torch.save(model.state_dict(), tmp_path / "car.pt")
    assert torch.equal(load_model(tmp_path / "car.pt")(images), model(images))


def test_resumed_evolution_equals_uninterrupted_evolution(tmp_path: Path) -> None:
    config = dataclasses.replace(
        CONFIG, population=4, parents=2, elites=1, generations=2, tracks_per_generation=1
    )
    full = evolve(config, tmp_path / "full")
    evolve(config, tmp_path / "cut", stop_after=0)
    resumed = evolve(config, tmp_path / "cut", resume=True)
    for a, b in zip(full, resumed, strict=True):
        assert {**a, "seconds": 0} == {**b, "seconds": 0}

    with gzip.open(tmp_path / "cut" / "drives" / "001.json.gz", "rt") as file:
        saved = json.load(file)
    assert len(saved["cars"]) == 4 and len(saved["expert"]) == 1
    best = max(car["score"] for car in saved["cars"])
    assert best == pytest.approx(full[1]["best"], abs=1e-3)
    assert (tmp_path / "cut" / "best" / "001.pt").is_file()
