# Self-driving mini RC car

A small car that follows a taped track with one camera and a neural network, stops before obstacles, and
parks forwards, backwards and sideways. Everything is built and tested in its own simulator, before any
hardware is bought.

![The network drives a track it has never seen. Left: its camera. Right: its path.](docs/media/driving.gif)

*The finished network in one of its final tests, with random colours, light, shadows, camera position and
delay. On the left is all that it sees, on the right its path.*

**Status:** the simulator part is finished. The real car comes next, so nothing here has been
shown on real hardware yet. See [PLAN.md](PLAN.md) for the plan and [docs/LOG.md](docs/LOG.md) for every
measurement.

## Try it

Needs [uv](https://docs.astral.sh/uv/), which also installs Python 3.12. The finished networks are in `models/`.

```bash
uv sync
uv run python -m ml.evaluate models/driver.onnx --randomize      # the network drives 20 tracks
uv run python -m ml.one_car test --lots 30000 100                # the car parks in 100 lots
```

To watch all cars learn, in 3D and generation by generation, start the [web page](#web-page).

## Results

Each finished car drove its final tracks or lots once, after all choices had been made.

| Final test | Target | Result |
|---|---|---|
| Driving, 2 laps on new tracks with random conditions | 18 of 20 tracks | **19 of 20** |
| Stopping before an obstacle on a straight | 50 of 50 | **50 of 50** |
| Parking, one car in 3,000 mixed lots | at least 99% | **99.4%** |
| Parking, parked cars touched | 0 | **0** |

In the parking test, sensors are noisy, commands arrive late, the wheels are crooked and the car is wrong about where its
space is. It refused 164 of 3,164 lots, all beside the lane, because it could not measure the space well enough.

**What made the driving robust?** The same network with different training data, on 100 validation tracks with random conditions:

| Training data | Tracks finished |
|---|---|
| One perfect world, always in the centre | 9 |
| + recovering from mistakes | 17 |
| Random conditions, always in the centre | 93 |
| Random conditions + recovering | 98 |
| + two rounds of DAgger | 99 |
| + the same number of frames from the automatic driver instead | 100 |

Changing the world in every drive made by far the largest difference. DAgger gave no clear benefit here.

## How it works

```mermaid
flowchart LR
    camera[Camera image] --> crop[Crop and resize] --> net["Steering network<br/>63,607 weights"]
    net --> safety[Safety layer]
    ring[12 distance sensors] --> safety --> car[Car: simulated now, real later]
    ring --> finder[Space finder]
    space[Wanted space] --> finder --> way{Which way fits?}
    way --> parking["Three parking networks<br/>1,946 weights together"]
    parking --> guard[Parking guard] --> car
    ring --> guard
```

- **Driving is learned by copying.** An automatic driver, which knows the exact track, shows the right steering for 40,000 images.
- **Parking is learned by evolution.** Nobody shows the cars how to park. They only get a score for where they end up, and the best ones
  breed the next generation.
- **Networks are never trusted alone.** Plain code checks every command with the distance sensors and stops the car in time.
- `car/` does not know the simulator (`sim/`), so the same code can later run on a real car. `ml/` trains and tests, `tools/` are
  small programs, and `web/` plays back recorded drives.

## What failed and how it was fixed

| What went wrong | What fixed it |
|---|---|
| A network that was perfect in one world finished 5 of 20 tracks with other light and colours | Another world in every training drive |
| One distance sensor at the front was too late in bends | A ring of 12 sensors, and checking the curve that the car will drive |
| Parking backwards and sideways did not evolve: the moves spoiled each other | One small network for every move |
| Cars that parked perfectly failed with the errors of a real car (157 of 1,000 forwards) | Evolving with these errors, and a guard that stops in time |
| Sideways got stuck at about 98% | Looking at single failures: the car took "nothing seen" for a parked car |

Failed and stopped runs are kept, with the reason, on the project history page.

## Limitations

- **Everything is simulated.** The size of the sensor noise, the delay and the other errors are assumptions. They must be measured on the real car.
- The parking car knows exactly how far it has driven. A real car must measure this, for example with encoders on the wheels.
- It is told which space it should use and of which kind it is. It does not search for one.
- Parking sideways passed its own final check with no margin: 2,970 of 3,000, where 2,970 were needed.
- The one failed track had lines hardly brighter than the floor, a blurred image and a long delay.
- Every network was trained once. Another random seed can change the results a little.

## Work with it

```bash
uv run ruff check .
uv run pytest
```

### Drive the simulator

```bash
uv run python -m tools.play
```

Arrow keys drive, `B` drives backwards, `Space` stops, `R` resets, `N` loads the next track, `C` starts and stops
recording, `Esc` quits. Recordings are saved in `data/manual/`.

### Generate training data

```bash
uv run python -m tools.generate --split train --frames 20000
uv run python -m tools.generate --split val --frames 4000
uv run python -m tools.inspect_data data/train
```

This needs about 230 MB in `data/`. The last command saves sample images and histograms in
`runs/inspect/`.

### Train the network

```bash
uv run python -m ml.train
```

It uses the GPU if there is one (`--device cpu` overrides this) and saves the best network,
the settings and a chart in `runs/train-<time>/`. `--resume` continues an interrupted run.

### Test the driving

```bash
uv run python -m ml.evaluate runs/train-<time>/best.pt
```

The network drives 20 unseen tracks. `--randomize` gives every run other conditions. The results, the paths and a video are saved in
`runs/eval-<time>/`.

### Make it robust

`--randomize` also works for `tools.generate`. Train on that data to get a network that copes with
other floors, light, camera positions and delays. The exact commands for the finished network, and
what each step contributed, are in the M8 section of [docs/LOG.md](docs/LOG.md).

### Export and safety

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

### Evolution

```bash
uv run python -m ml.evolve
```

A second way to learn, without an expert to copy: 48 cars with random networks drive, and the
best ones breed the next generation. `--resume` continues, also after raising `generations` in
`configs/evolve.yaml`.

### Parking

```bash
uv run python -m tools.lot_sheet                                 # pictures of random parking lots
uv run python -m ml.evolve_parking --way forwards                # writes runs/park-forwards-<time>/
uv run python -m ml.evaluate_parking runs/park-forwards-<time>/  # test in lots it never saw
```

Cars with tiny random networks learn to park by evolution. They use the 12 distance sensors and the
place of the wanted space, and control steering and speed. `--errors` adds the errors of a real car.

```bash
uv run python -m ml.one_car build FORWARDS_RUN BACKWARDS_RUN SIDEWAYS_RUN   # one car from three runs
uv run python -m ml.one_car test --lots 30000 1000                          # all kinds of spaces mixed
```

This car looks at how the space lies beside the lane and chooses the way that fits.

## Web page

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

**The finished car** shows the one car that parks in every kind of space (`uv run python -m tools.build_one_car`).

**Project history** has a timeline of everything that was trained and evolved, and a page for every run
with its goal, settings, curve, tests and, for the parking cars, some generations to watch. Runs that failed
are there too. **Compare** puts up to three of them side by side. The words are in `docs/history.yaml`.
The numbers come from the files in `runs/`: `uv run python -m tools.build_history` (add `--replays` to
record the generations again).

**Deploy to Vercel:** import this repository at vercel.com/new, set **Root Directory** to `web`
and press Deploy. Everything else is detected, and no environment variables are needed. Vercel
then deploys every push to `main`.

## Acknowledgements

- PilotNet: M. Bojarski et al., *End to End Learning for Self-Driving Cars*, 2016.
- DAgger: S. Ross, G. Gordon and D. Bagnell, *A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning*, 2011.
- Separable CMA-ES: R. Ros and N. Hansen, *A Simple Modification in CMA-ES Achieving Linear Time and Space Complexity*, 2008.
- PyTorch, ONNX Runtime, OpenCV, NumPy, SciPy, pygame, Next.js and Three.js.
