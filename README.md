# Self-driving mini RC car

A small RC car that learns to follow a taped track with one camera and a neural network.
The software is built and tested in its own simulator before any hardware is bought.

**Status:** the simulator, an automatic driver and training data generation work.
There is no trained network yet.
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
