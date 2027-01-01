import numpy as np
import torch

from ml.one_network import ALL_INPUTS, all_inputs, collect, drive_with, fit, weights_of
from ml.park import DEAD_ZONE_MPS, INPUTS, OUTPUTS, SPEED_MPS


def small_model() -> torch.nn.Sequential:
    torch.manual_seed(1)
    return torch.nn.Sequential(
        torch.nn.Linear(ALL_INPUTS, 8),
        torch.nn.Tanh(),
        torch.nn.Linear(8, OUTPUTS),
        torch.nn.Tanh(),
    )


def test_the_network_drives_as_it_was_trained() -> None:
    model, rng = small_model(), np.random.default_rng(0)
    inputs, move = rng.normal(size=(50, INPUTS)), rng.integers(0, 5, 50)
    steering, speed = drive_with(weights_of(model), "backwards")(inputs, move, np.ones(50, bool))
    seen = all_inputs(inputs, "backwards", move)
    assert (seen[:, INPUTS:].sum(axis=1) == 2).all()  # one way and one move
    out = model(torch.tensor(seen, dtype=torch.float32)).detach().numpy()
    assert np.allclose(steering, out[:, 0], atol=1e-5)
    fast = np.abs(out[:, 1]) * SPEED_MPS > DEAD_ZONE_MPS + 1e-5
    assert np.allclose(speed[fast], out[fast, 1] * SPEED_MPS, atol=1e-5)
    assert (speed[~fast] == 0).sum() >= (~fast).sum() - 1


def test_it_learns_from_what_the_finished_car_does() -> None:
    seen, shown = collect(None, [0, 1, 2, 3, 4, 5])
    assert seen.shape[1] == ALL_INPUTS and shown.shape == (len(seen), OUTPUTS)
    assert np.abs(shown).max() <= 1 and len(seen) > 300
    model = small_model()
    first = fit(model, seen, shown, 1e-2)
    for _ in range(4):
        last = fit(model, seen, shown, 1e-2)
    assert last < first
    # A network drives, and the finished car still says what it would do
    own, answers = collect(weights_of(model), [0, 1])
    assert len(own) == len(answers)
