# Self-driving mini RC car

A small RC car that learns to follow a taped track with one camera and a neural network.
The software is built and tested in its own simulator before any hardware is bought.

**Status:** the simulated track, car physics and camera work. There is no trained network yet.
See [PLAN.md](PLAN.md) for the plan and [docs/LOG.md](docs/LOG.md) for progress.

## Setup

Needs [uv](https://docs.astral.sh/uv/), which also installs Python 3.12.

```bash
uv sync
uv run ruff check .
uv run pytest
```
