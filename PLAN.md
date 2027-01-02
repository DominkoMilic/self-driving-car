# Self-driving mini RC car: project plan

This file is the working brief for the coding agent. Read all of it before writing code.

## 1. Goal

Build a small RC car that drives a taped track by itself using one camera and a neural network. All software is written and tested in our own simulator first. Hardware is bought only after the software works.

**Definition of done, software phase:** a network trained only on simulator data finishes at least 18 of 20 unseen tracks (2 laps each) without leaving the road, runs from an ONNX file, and stops for obstacles.

**Purpose:** a portfolio/CV project and possibly a university thesis. Readable code, honest measurements and good documentation matter as much as the result.

### Not in scope for now

- Donkeycar, ROS 2, Unity, Godot or any 3D engine
- Lidar, mapping, reinforcement learning (except the evolution experiment in M7A, added by the owner on 2026-12-31)
- Stop sign or object detection (possible later, trained on real photos)
- Predicting throttle with the network. Version 1 predicts steering only.

## 2. Rules for the agent

1. Work on one milestone at a time, in order. Do not start the next until every acceptance check passes.
2. Run the checks and show real output. Never report a result that was not measured. If a target is missed, say so and show the numbers.
3. Do not lower a target, change an evaluation seed or edit a test to make it pass. Propose the change and wait for the owner.
4. At the end of each milestone, update `docs/LOG.md` with what was built, the measured results, and what failed and why.
5. Commit at the end of each milestone. Ask before pushing or making anything public.
6. Ask before adding a dependency not listed in section 3.
7. Never put passwords, SSH keys or tokens in the repository.
8. Do not write `car/real.py` or buy or order anything until the owner says the hardware phase has started.
9. Keep it simple: plain functions and small classes, type hints, no framework or plugin system.

Stop and ask the owner to look at the result where a milestone says **Owner check**.

## 3. Environment

- Development machine: MacBook Air M3, macOS, Apple Silicon
- Python 3.12, managed with `uv`, with a committed lock file
- Runtime: `numpy`, `scipy`, `opencv-python-headless`, `pygame`, `pyyaml`, `torch`, `onnx`, `onnxruntime`, `matplotlib`
- Development: `pytest`, `ruff`
- Replay page only (`web/`): Node.js 22, `next`, `react`, `three`, `typescript`, `tailwindcss`, `eslint`
- Use `opencv-python-headless`, not `opencv-python`. All windows and keyboard input go through `pygame`, which avoids two libraries both bundling SDL on macOS.
- Device selection order: `cuda`, `mps`, `cpu`. Every script takes `--device` to override it.
- The simulator must run without a window, so it works in tests and on a cluster.

## 4. Repository layout

```text
rc-car/
├── PLAN.md
├── CLAUDE.md              # short: commands, conventions, current milestone
├── README.md
├── pyproject.toml
├── configs/
│   ├── car.yaml           # size, steering, speed, delays
│   ├── camera.yaml        # position, pitch, field of view, crop
│   ├── track.yaml
│   ├── randomize.yaml
│   └── train.yaml
├── car/
│   ├── interfaces.py      # Camera, Actuator, DistanceSensor, Command
│   ├── preprocess.py      # the ONLY place images are cropped/resized
│   ├── policy.py          # expert, PyTorch and ONNX policies
│   ├── safety.py
│   ├── drive.py           # main control loop
│   └── real.py            # hardware phase only
├── sim/
│   ├── track.py
│   ├── physics.py
│   ├── camera.py
│   ├── world.py           # ties the parts together, implements interfaces
│   ├── expert.py          # pure pursuit driver
│   └── randomize.py
├── ml/
│   ├── dataset.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py        # closed-loop driving test
│   ├── evolve.py          # evolution experiment (M7A)
│   └── export.py
├── tools/
│   ├── play.py            # drive with the keyboard
│   ├── generate.py        # automatic data generation
│   └── inspect_data.py    # contact sheets and histograms
├── web/                   # replay page (M7B), a Next.js app
├── jobs/train.pbs
├── docs/LOG.md
└── tests/
```

`data/`, `runs/` and model files are git-ignored.

**Main design rule:** `car/` must never import from `sim/`. The control loop receives objects that match the interfaces and does not know whether they are simulated or real.

## 5. Conventions and interfaces

Fix these on day one. Most bugs in this kind of project are sign or unit errors.

- SI units everywhere: metres, seconds, radians. Degrees only in config files, converted on load.
- World frame: x right, y up, seen from above. Heading is counter-clockwise from +x.
- Car frame: x forward, y left, origin at the centre of the rear axle.
- `steering` is in [-1, 1]. **Positive means left.**
- `speed` is a target in m/s. Negative means backwards (since M9B).
- Images are RGB `uint8`, height x width x 3. Convert at the edges if a library uses BGR.

```python
@dataclass(frozen=True)
class Command:
    steering: float   # -1 (right) .. 1 (left)
    speed: float      # target speed, m/s

@dataclass(frozen=True)
class Frame:
    image: np.ndarray  # RGB uint8
    t: float           # capture time, seconds, monotonic

class Camera(Protocol):
    def read(self) -> Frame: ...

class Actuator(Protocol):
    def apply(self, cmd: Command) -> None: ...
    def stop(self) -> None: ...

class DistanceSensor(Protocol):
    def read(self) -> float | None: ...   # metres; None = invalid reading
```

## 6. Starting parameters

These are assumptions for a small car. All live in config files and get replaced by measurements once the real car exists.

| Parameter | Value |
|---|---|
| Wheelbase | 0.17 m |
| Maximum steering angle | 25 degrees |
| Steering lag (time constant) | 0.08 s |
| Speed lag (time constant) | 0.25 s |
| Maximum speed | 1.2 m/s |
| Physics step | 0.01 s |
| Control rate | 20 Hz |
| Road width | 0.50 m |
| Minimum centre line radius | 0.70 m |
| Camera height | 0.12 m |
| Camera pitch | 20 degrees down |
| Horizontal field of view | 100 degrees |
| Camera image | 320 x 240 |
| Network input | 200 x 66 |

The car's tightest turn is `0.17 / tan(25 deg)`, about 0.36 m, so the 0.70 m minimum leaves room for correction.

## 7. Milestones

### M0. Project setup

Create the layout, configs, config loader, linting and a first test.

**Accept when:** `uv sync`, `uv run ruff check .` and `uv run pytest` all succeed from a fresh clone.

### M1. Track and physics

**Track.** Generate a closed centre line in polar form, which cannot cross itself:

```text
r(theta) = R * (1 + sum over k=2..5 of a_k * cos(k*theta + phase_k))
```

- `R` uniform in 2.2 to 2.8 m
- draw `a_k` as uniform(0, 1) / k, then rescale so they sum to a uniform value in 0.10 to 0.35
- resample to equal spacing along the length (about 1,200 points)
- reject the track if the minimum radius is under 0.70 m, if two parts of it more than 2 m apart along the road come closer than 0.80 m, or if the road does not fit in an 8 x 8 m world
- the same seed must always give the same track

Quick prototype result: about 86% of random tracks were accepted, with lengths of about 14 to 19 m.

**Physics.** Kinematic bicycle model with first-order lag on steering and speed:

```text
steer += (target_steer - steer) * dt / tau_steer
v     += (target_v - v) * dt / tau_speed
x     += v * cos(heading) * dt
y     += v * sin(heading) * dt
heading += v / wheelbase * tan(steer) * dt
```

**Also needed:** signed distance to the centre line, progress along the track, lap counter, and an off-track flag (car reference point more than half a road width from the centre line). The lap counter must handle crossing the start line and must not count driving backwards.

**Accept when tests show:**
- constant steering drives a circle with radius within 2% of `wheelbase / tan(angle)`
- positive steering increases heading
- 200 seeds give valid tracks that obey every limit
- the same seed and commands reproduce the same path

### M2. Camera

Draw the track once as a top-down texture at 200 pixels per metre (1600 x 1600). Markings: solid white edges, dashed centre line, plain floor. Keep markings left/right symmetric, because training mirrors the images.

For each frame:
1. For every pixel, precompute its ray in the car frame from field of view, pitch and height, and where it hits the floor. This never changes unless the camera moves, so cache it.
2. Rotate and translate those floor points by the car's pose.
3. Sample the texture with `cv2.remap`.
4. Fill pixels above the horizon with a background colour, and points outside the world with floor colour.

With the parameters above, focal length is about 134 px and the horizon is at about row 71. `preprocess.py` keeps rows 75 to 181, then resizes to 200 x 66. This covers floor from about 0.12 m to 4.7 m ahead of the camera.

**Accept when:**
- a floor marker at a known position appears within 2 px of its calculated position
- a marker to the car's left appears in the left half of the image
- rendering runs at 100 frames per second or more on the Mac
- **Owner check:** a sheet of 12 camera views next to their top-down positions looks right

### M3. Manual driving

`tools/play.py` opens a window with the camera view, a top-down view, speed and distance from centre. Arrow keys drive, `R` resets, `N` loads a new track, `Space` stops, `C` starts and stops recording.

**Accept when:** **Owner check:** the owner completes a lap and steering feels correct, and a recorded run loads without errors.

### M4. Automatic driver

Pure pursuit on the true centre line. Aim at a point ahead by `clamp(0.3 + 0.3 * v, 0.35, 0.9)` metres:

```text
angle = atan2(2 * wheelbase * sin(alpha), distance_to_target)
steering = clamp(angle / max_steer, -1, 1)
speed = 1.2 - 0.6 * abs(steering)
```

Quick prototype result: 50 of 50 tracks completed, never more than 0.05 m from the centre, even with 0.15 s of command delay.

**Accept when:** it completes 2 laps on 50 of 50 seeds, both directions, with a maximum centre error under 0.10 m.

### M5. Data generation

`tools/generate.py` drives many tracks and saves data without a window.

**Recovery data is the point of this step.** Perfect driving alone teaches the network nothing about getting back to the centre.

- **Noise:** drive with `expert + noise`, but save the clean expert steering as the label. Use smooth noise, `n = 0.9 * n + normal(0, 0.05)`, updated at 20 Hz. In the prototype, 0.05 finished every track, 0.10 left the road on 8 of 50, and 0.15 almost always left it. Start at 0.05.
- **Bad starts:** begin runs up to 0.15 m off centre and up to 20 degrees off heading.
- **Both directions**, in equal amounts.
- End a run when the car leaves the road and drop its last 0.5 s.
- The label belongs to the state in which the image was captured. Do not shift it in time.

Format:

```text
data/<dataset>/<run_id>/
├── meta.json      # track seed, direction, config, git commit
├── log.csv        # frame, t, steering_label, steering_applied, speed, center_error, heading_error
└── images/000000.jpg
```

**Seed ranges, never mixed:**

| Use | Track seeds |
|---|---|
| Training | 0 to 9,999 |
| Validation | 10,000 to 10,999 |
| Final test | 20,000 to 20,019 |

Split by track, never by frame. Neighbouring frames are nearly identical, so a random frame split gives falsely good results.

**Accept when:** 20,000 training and 4,000 validation frames exist, `inspect_data.py` shows a steering histogram balanced left/right, and **Owner check:** 50 random images with the steering drawn on them look right.

### M6. Model and training

PilotNet: five convolutions (24, 36, 48 filters of 5x5 with stride 2, then 64 and 64 of 3x3), then dense layers of 100, 50, 10 and 1. For a 3 x 66 x 200 input that is 252,219 parameters. Limit the output with `tanh`.

- Put image normalisation inside the model, so the exported file includes it.
- Loss: Huber on steering. Optimiser: AdamW, learning rate 1e-3, batch 128, early stopping.
- Mirror images with 50% chance and negate the steering label.
- Fix random seeds. Save config, git commit, curves and best checkpoint in `runs/<run_id>/`.
- Also save the network before training and after every epoch, for the replay page (M7B).
- Support `--resume`, because cluster jobs have time limits.
- Also report two simple baselines: always steer 0, and always steer the mean.

**Accept when:** the network can overfit 100 images (proves the code learns), validation error clearly beats both baselines, and training runs on `mps`.

### M7. Driving test

Low validation error does not prove the car can drive. `ml/evaluate.py` lets the network drive and reports per track: finished or not, laps, off-track count, mean and maximum centre error, and steering smoothness. It writes `results.json` and a video.

Use validation seeds while developing. Run the final test seeds only when a model is considered finished, and log every time they are used.

**Accept when:** the network finishes 2 laps on at least 16 of 20 validation tracks, with no randomisation.

**Owner check:** this is the moment to show the video to the professor.

### M7A. Evolution experiment

Added by the owner. A second way to learn, without copying the expert: a population of cars drives, the best ones are kept, and changed copies of them form the next generation.

- **Camera only.** The network sees the same `car/preprocess.py` image as M6, reduced further, never the car's true position. Otherwise the result could not move to the real car.
- **Small network**, because evolution becomes slow with the 252,219 parameters of PilotNet. It predicts steering only. Speed follows the same rule as in M7.
- **Score.** Reward: distance driven forwards along the track. Punishment: leaving the road (which also ends the run), driving backwards, distance from the centre and jerky steering. All weights live in a config file.
- **Next generation.** Keep the best few unchanged. Make the rest by mixing two good parents and adding small random changes.
- Every car in a generation drives the same tracks. The tracks change between generations, so the cars cannot memorise one. Use training seeds only.
- Fix random seeds, support `--resume`, and save the best network, the score statistics and the path of every car in every generation.
- Check the driving by eye as well as the score: evolution finds loopholes in a badly designed score.

**Accept when:** the best car of the last generation finishes 2 laps on at least 16 of 20 validation tracks (the M7 target), and a table compares it with the M6 network on the same tracks. If the target is missed, report the numbers.

### M7B. Replay web page

Added by the owner. A page that shows how the cars improve.

- The Python simulator drives and saves the paths. The page only plays them back, so it shows measured results and there is no second simulator.
- Top-down track with the cars drawn at their recorded positions, and the expert as an optional ghost car.
- Views the owner can switch between:
  1. **One generation:** pick any generation and see all of its cars at once.
  2. **One car:** pick a single car of that generation and see only that one, with its camera view, score and the reason its run ended.
  3. **Best of every generation:** the best car of each generation on the same track at the same time, one colour per generation, with a legend to show or hide each one.
- Controls: previous and next generation, track, play, pause, restart, time slider and speed. Optionally move on to the next generation by itself.
- A chart shows the best and average score per generation. Clicking a point opens that generation.
- For a fair comparison, view 3 uses tracks that every generation's best car drives, separate from the changing tracks used for scoring.
- Two sources: evolution generations (M7A), and the network saved after each training round (M6).
- Changed by the owner: Next.js, React, TypeScript and Tailwind, hosted on Vercel. All pages are static; there is no server-side program. The packed drives in `web/public/replay/` are committed, because Vercel cannot run the simulator.

**Accept when:** the page plays recorded runs from both sources, the positions shown match the saved data, and **Owner check:** the owner can see the improvement between generations.

### M8. Make it robust

1. **Randomise per run:** floor and line colours, brightness, contrast, shadows, blur, image noise, camera height (+/-10%), pitch (+/-3 degrees), field of view (+/-5%), steering lag, steering offset, and 0 to 150 ms of extra command delay.
2. **DAgger:** let the network drive, have the expert label every frame, add those frames, retrain. Do 2 or 3 rounds.
3. **Compare honestly:** PilotNet against one smaller and one larger network. Report parameters, driving results and inference time.
4. **Ablation:** with and without noise recovery, randomisation and DAgger. This table is the most valuable part for a CV or thesis.

**Accept when:** at least 18 of 20 final test tracks are finished with randomisation on.

### M9. Safety and export

**Safety layer**, applied after the network and independent of it:
- limit steering, steering rate and speed
- stop if `distance < margin + v * delay + v^2 / (2 * braking)`
- stop if the newest camera frame is older than 200 ms
- stop on an invalid command (NaN or infinity), an exception, or repeated invalid sensor readings
- after an emergency stop, stay stopped until a person resets it

Add simple obstacles and a ray-based distance sensor to the simulator.

**Export:** ONNX, run with `onnxruntime`.

**Accept when:** ONNX and PyTorch outputs differ by less than 1e-4 on 500 images, every safety rule has its own test, the car stops before 50 of 50 obstacles placed on straights, and the ONNX model repeats the M8 driving result.

### M9A. Surround sensing (added at the owner's request)

1. The 12 distance sensors overlap, so that no direction is left unmeasured.
2. From their readings, calculate the free space between the car's **body** and the nearest object, for every sensor.
3. Like the parking aid of a real car, turn that distance into 5 warning levels per sensor. The levels are limits in `configs/distance_ring.yaml`.
4. The replay page shows the levels around the car. The newest level blinks, faster when closer. It can be switched off.

**Accept when:**
- an object 2 cm wide is seen in all 360 directions (1 degree steps) at 5 cm, 10 cm, 50 cm and 1 m from the body
- the free space is never more than 1 cm too large and at most 5 cm too small, on 1,000 random places up to 50 cm from the body
- the stop tests give at least the results of the ring without overlap: 50 of 50 on straights, at random places, and driving past obstacles beside the road
- owner check: the levels are easy to understand on the page

### M9B. Driving backwards

1. Allow negative speed in `Command`, the physics and the safety layer. This changes the convention "speed is never negative" in section 5.
2. The safety layer checks the curve behind the car in the same way as the one ahead.

**Accept when:** the turning circle backwards is within 2% of the calculated one, every safety rule also passes its test backwards, and the car stops before 50 of 50 obstacles behind it.

### M9C. Evolving to park (the owner's idea)

1. **A new map: parking lots.** Random lots with lanes, marked spaces and parked cars, in three kinds: beside the lane (parallel parking), at a right angle, and slanted. Sizes, free spaces and starting places are different in every lot.
2. **Three ways to park:** backwards into a space, forwards into a space, and sideways between two cars.
3. **Evolution learns it**, as in M7A. Each car has a small network that controls steering and speed, forwards and backwards. It sees the free space of the 12 sensors, its own steering and speed, and where the wanted space is.
4. **Score:** closer to the middle of the space and better aligned is better. Touching something ends the run. Changing direction often and taking long costs a little.
5. Start with one easy kind and make the lots harder from generation to generation. Train the three ways separately first, then try one network for all of them.
6. The replay page shows the parking lots and every generation, in the top view and in 3D.

On a real car, the place of the wanted space must come from the sensors and the distance driven. The simulator gives it exactly at first. Add errors to it before the hardware phase.

**Accept when**, for each of the three ways, on 50 lots that were not used during evolution: the best car parks in at least 45 without touching anything, ends completely inside the space and within 10 degrees of its direction. Report the best car of generation 0 on the same lots next to it.

**Reliability (the owner's rules, 2027-01-01).** 50 lots cannot show how safe parking is: a car that fails once in 20 times still passes such a test about 8 times in 100. Before one car learns all three ways, and with the guard (`car/parking_guard.py`) and the errors of a real car (`configs/parking_errors.yaml`), for each way on 3,000 new lots that the car accepts:

- **Touching a car:** 0. This means less than about 1 in 1,000, with 95% certainty. No test can show 100%.
- **Not parked:** at most 1 in 100, and always a safe stop.
- **Refused:** before parking, the car measures the space and refuses it if it is too tight. How many it refuses is always reported, so that skipping lots cannot hide failures.

### M9D. Project history on the web page (the owner's idea)

Everything that was trained and evolved can be looked at later, each on its own page:

1. **Overview:** a timeline of all milestones with what was tried, the result and a link to its page.
2. **One page for every training and evolution:** its goal, what it started from, its settings, the curve over all generations or epochs, the test results, and some of its generations to replay. Runs that failed or were stopped are shown too, with the reason.
3. **Compare:** choose two or more runs and see their curves and test results together.

The numbers come from the files of the runs, never typed in by hand. Runs with different tests are not compared as if the tests were the same.

**Accept when** every run named in `docs/LOG.md` has a page, its numbers agree with the log, and the page still loads quickly on a phone.

### M9E. Going around obstacles (the owner's decision, 2027-01-02)

Until now the car stops before everything that stands on the road. Now it drives around it if there is room.

1. **Road finder:** a small network that says, from the camera image, where the middle of the road is, also when the car is beside it, turned, or when an obstacle hides a part of the lines. It learns from simulated images with exact labels.
2. **Going around** (`car/go_around.py`, plain code): slow down, compare the room on both sides with the 12 sensors, drive past on the better side and return to the middle. If there is not enough room, stop before the obstacle. If the obstacle goes away, drive on.
3. On a free road, the finished driving network drives as before. The safety layer checks every command, as before.

"Room" means that the widest gap between the obstacle and the edge of the road is at least 24 cm: the 16 cm of the car and 4 cm on both sides. The whole body of the car must stay on the road.

**Narrow gaps (the owner's wish, 2027-01-02):** the car also tries gaps of only 20 to 24 cm, 2 to 4 cm on both sides, and creeps through them. Here, 0 touches is a rule too. How many it passes is measured and reported, without a target: the sensors are wrong by about 1 cm, so sometimes the car cannot know that it fits, and then it must stop.

**Accept when**, with randomised conditions and noisy sensors, on tracks that were never used before:
- **Laps with room:** 1,000 laps with three obstacles of random size, place and side on the road, and some beside it. 0 touches, and at most 1 in 100 obstacles not passed (stopped, or any part of the body left the road).
- **No room:** 1,000 drives towards an obstacle that leaves less than 18 cm. 0 touches, and the car stops every time.
- **Narrow gaps:** 1,000 laps with gaps of 20 to 24 cm. 0 touches. The part that it passes is reported.
- On a road without obstacles, the car drives as well as before.
- Owner check: the drives on the web page look right.

### M9F. One complete drive (the owner's decision, 2027-01-02)

A parking lot next to the track. One program follows the track, goes around an obstacle, leaves the track at the lot, and parks in the space it was told. The same finished parts do the work, and one small program decides which of them drives.

**Accept when**, on 1,000 new tracks with lots of all kinds: 0 touches, and at least 97 in 100 drives that were not refused end parked. This is lower than the 99 in 100 of each part, because the mistakes of the parts add up. Owner check: the whole drive on the web page, in 3D.

### M10. Supek cluster (only after the professor arranges access)

The project does not depend on this. It is for the comparisons in M8 and later, larger models.

- Supek uses **PBS Pro**, so jobs are submitted with `qsub`, not Slurm's `sbatch`.
- Access is for registered research, theses and teaching. For a thesis, the mentor submits the request.
- Results produced there must acknowledge the SRCE service.
- **Not confirmed, check the SRCE wiki first:** GPU queue name, time limits, memory limits, and how PyTorch is provided.
- The owner logs in and submits jobs. The agent only prepares files.

Template:

```bash
#!/bin/bash
#PBS -N rc-car-train
#PBS -q gpu
#PBS -l select=1:ncpus=8:ngpus=1:mem=32GB
cd "$PBS_O_WORKDIR"
# load PyTorch here, following the SRCE documentation
python -m ml.train --config configs/train.yaml --device cuda --resume
```

**Accept when:** a one-epoch test job finishes and gives results similar to the Mac.

### M11. Hardware (only when the owner starts it)

Expected parts: Raspberry Pi 5 (4 GB), wide-angle camera, small car chassis with real steering, motor driver, distance sensor, battery, microSD card. Check that the chassis has **steered front wheels**. Parking needs two things that are not in this list: distance sensors all around the car (the simulator has 12, each with 8 zones), and a way to measure how far the car has driven, for example encoders on the wheels. Many cheap kits turn by running the left and right wheels at different speeds, which does not match our physics.

Order of work:
1. Test each part alone, with the wheels off the ground.
2. **Independent motor cut-off.** Many PWM boards keep sending the last command if the program crashes, so software alone is not enough. Use a hardware or microcontroller timeout, plus a switch that cuts motor power.
3. Write `car/real.py` using the same interfaces.
4. Measure wheelbase, maximum steering, speed, braking and total delay. Calibrate the camera. Update the configs and retrain.
5. Drive manually and record real data.
6. Run the network without connecting the motors, and compare its steering to the human's.
7. Drive slowly on a taped track, at about 0.3 m/s, with a hand on the switch.
8. Fine-tune on real data, then increase speed gradually.

**Accept when:** 10 laps in a row without help, on video, with loop time and interventions reported.

## 8. Known risks

| Risk | What to do |
|---|---|
| Good validation error, bad driving | Trust M7, not the loss. Check recovery data first. |
| Car drifts to one side | Check steering sign, mirrored labels and left/right balance |
| Car weaves | Check delay, speed and label timing |
| Training and driving see different images | Both must use `car/preprocess.py`; add a test |
| Works in the simulator, fails in reality | More randomisation, measured parameters, some real data |
| Evolution finds a loophole in the score | Watch the replays, and judge by the M7 driving test instead of the score |
| Simulator grows forever | Freeze its features after M9F |

## 9. README for the finished project

Short description, driving video at the top, architecture diagram, how to run it in three commands, results table with the ablation, what failed and how it was fixed, limitations, and acknowledgements.

## 10. First task

Read this file. List anything unclear or contradictory. Then create `CLAUDE.md`, complete **M0 only**, show the check results, and stop.
