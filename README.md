# Self-driving mini RC car

A small RC car that learns to follow a taped track with one camera and a neural network.
The software is built and tested in its own simulator before any hardware is bought.

**Status:** in the simulator, a neural network drives by camera alone. It finished 2 laps on 20 of
20 tracks that it had not seen before, in both directions.
See [PLAN.md](PLAN.md) for the plan and [docs/LOG.md](docs/LOG.md) for progress.

## Setup

Needs [uv](https://docs.astral.sh/uv/), which also installs Python 3.12.

```bash
uv sync
uv run ruff check .
uv run pytest
```

## Drive the simulator

```bash
uv run python -m tools.play
```

Arrow keys drive, `Space` stops, `R` resets, `N` loads the next track, `C` starts and stops
recording, `Esc` quits. Recordings are saved in `data/manual/`.

## Generate training data

```bash
uv run python -m tools.generate --split train --frames 20000
uv run python -m tools.generate --split val --frames 4000
uv run python -m tools.inspect_data data/train
```

This needs about 230 MB in `data/`. The last command saves sample images and histograms in
`runs/inspect/`.

## Train the network

```bash
uv run python -m ml.train
```

It uses the GPU if there is one (`--device cpu` overrides this) and saves the best network,
the settings and a chart in `runs/train-<time>/`. `--resume` continues an interrupted run.

## Test the driving

```bash
uv run python -m ml.evaluate runs/train-<time>/best.pt
```

The network drives 20 unseen tracks. The results, the paths and a video are saved in
`runs/eval-<time>/`.

## Evolution

```bash
uv run python -m ml.evolve
```

A second way to learn, without an expert to copy: 48 cars with random networks drive, and the
best ones breed the next generation. `--resume` continues, also after raising `generations` in
`configs/evolve.yaml`.

## Replay page

```bash
uv run python -m tools.build_replay
```

Then open `runs/replay/index.html` in a browser; no server is needed. It plays back the latest
evolution run and the latest training run: all cars of a generation, one car with its camera
view, or the best car of every generation together.
