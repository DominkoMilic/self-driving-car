# Self-driving mini RC car

A small RC car that learns to follow a taped track with one camera and a neural network.
The software is built and tested in its own simulator before any hardware is bought.

**Status:** in the simulator, a neural network drives by camera alone. With other
colours, light, camera position and delay in every run, it finished 2 laps on 19 of 20 tracks that
it had not seen before, in both directions. It runs from an ONNX file, and a safety layer stops the
car before obstacles, also in bends.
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

Arrow keys drive, `B` drives backwards, `Space` stops, `R` resets, `N` loads the next track, `C` starts and stops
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

The network drives 20 unseen tracks. `--randomize` gives every run other conditions. The results, the paths and a video are saved in
`runs/eval-<time>/`.

## Make it robust

`--randomize` also works for `tools.generate`. Train on that data to get a network that copes with
other floors, light, camera positions and delays. The exact commands for the finished network, and
what each step contributed, are in the M8 section of [docs/LOG.md](docs/LOG.md).

## Export and safety

```bash
uv run python -m ml.export runs/train-<time>/best.pt
uv run python -m ml.evaluate runs/train-<time>/best.onnx --safety
uv run python -m tools.obstacle_test runs/train-<time>/best.onnx
```

The first command writes `best.onnx` and checks that it steers the same. The last one puts an
obstacle on 50 tracks and checks that the car stops before it. Add `--place anywhere` for obstacles
in bends, or `--place beside` for obstacles next to the road, where the car must not stop.

The car has a ring of 12 distance sensors (`configs/distance_ring.yaml`). The safety layer uses them
to check the curve that the car is about to drive.

## Evolution

```bash
uv run python -m ml.evolve
```

A second way to learn, without an expert to copy: 48 cars with random networks drive, and the
best ones breed the next generation. `--resume` continues, also after raising `generations` in
`configs/evolve.yaml`.

## Parking

```bash
uv run python -m tools.lot_sheet                                 # pictures of random parking lots
uv run python -m ml.evolve_parking --way forwards                # writes runs/park-forwards-<time>/
uv run python -m ml.evaluate_parking runs/park-forwards-<time>/  # test in lots it never saw
```

Cars with tiny random networks learn to park by evolution. They use the 12 distance sensors and the
place of the wanted space, and control steering and speed. Measured in 50 lots that were used only
once, after the evolution was finished: forwards 50 of 50, backwards 50 of 50,
sideways 48 of 50. These cars have perfect sensors and know their place exactly.

## Replay page

`web/` is a Next.js app that plays back the recorded drives: all cars of a generation, one car
with its camera view, or the best car of every generation together. **3D** shows the same drives
with a free camera, a camera that follows a car, or the view from the car. **Avoiding obstacles**
shows what the distance sensors measure. Like the parking aid of a real car, it shows five distance
levels in 12 directions. The levels, the sensor rays and the obstacles can be switched off. **Parking** shows every generation
of the parking cars in the same lots.

```bash
cd web
npm ci
npm run dev        # http://localhost:3000
```

The drives are in `web/public/replay/`. To replace them with your latest evolution and training
runs, run `uv run python -m tools.build_replay` in the repository root and commit the result. The
obstacle drives come from `uv run python -m tools.build_obstacles runs/train-<time>/best.onnx`, and the
parking drives from `uv run python -m tools.build_parking runs/park-<way>-<time>/`.

**Project history** has a timeline of everything that was trained and evolved, and a page for every run
with its goal, settings, curve, tests and, for the parking cars, some generations to watch. Runs that failed
are there too. **Compare** puts up to three of them side by side. The words are in `docs/history.yaml`.
The numbers come from the files in `runs/`: `uv run python -m tools.build_history` (add `--replays` to
record the generations again).

**Deploy to Vercel:** import this repository at vercel.com/new, set **Root Directory** to `web`
and press Deploy. Everything else is detected, and no environment variables are needed. Vercel
then deploys every push to `main`.
