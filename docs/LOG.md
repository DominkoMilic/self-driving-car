# Project log

## M0. Project setup (2026-12-30)

**Built:** package layout, five config files with the PLAN.md values, a config loader that
converts degrees to radians and rejects bad files, the `car/` interfaces, linting, tests and
a lock file. Folders and modules for later milestones are created when they are needed.

**Measured** on Linux x86-64 with Python 3.12, from a fresh clone: `uv sync` and
`uv run ruff check .` succeed, and `uv run pytest` passes 15 of 15 tests.

**Not tested:** macOS. The lock file has Apple Silicon wheels for every package needed there.
The locked OpenCV wheel needs macOS 15 or newer.

**Decisions**
- PLAN.md gives no place for the config loader. It is in `car/config.py`, because `sim/` and
  `ml/` may import from `car/` but not the reverse.
- An angle key without the `_deg` suffix is an error, so degrees cannot be read as radians.
- `command_delay_s: 0.0` is an assumption. PLAN.md gives no nominal delay.

**Found**
- PyTorch 2.16's default ONNX exporter fails without `onnxscript`, which is not in the
  allowed dependencies. The older exporter (`dynamo=False`) works without it: outputs
  differed by 1.8e-7 on one small convolution. To be decided before M9.
- PyYAML reads `1e-3` as text. The loader rejects it instead of passing on a string.

## M1. Track and physics (2026-12-30)

**Built:** random track generation, position lookup and off-track check (`sim/track.py`),
the bicycle model (`sim/physics.py`) and the lap counter (`sim/laps.py`).

**Measured** (Linux x86-64)

| Check | Target | Result |
|---|---|---|
| Circle radius, 6 steering values at 2 speeds | within 2% | worst error 0.005% |
| Positive steering increases heading | yes | yes |
| Seeds 0 to 199 obey every track limit | 200 | 200 |
| Same seed and commands give the same path | identical | identical |

All 53 tests pass. The limit tests compute curvature and separation with a different method
from the generator. As an extra check, a throwaway feedback driver at 0.8 m/s finished 2 laps
on seeds 0 to 11, at most 0.028 m from the centre.

**Differs from the prototype:** 82.9% of 3,000 random tracks were accepted, not about 86%.
Lengths were 13.9 to 19.1 m, as expected. The cause of the difference is not known.

**Decisions**
- The world is centred on the origin and tracks run counter-clockwise. Clockwise driving is
  added in M4, where it is first needed.
- A lap is a full circuit from where the run started, not from a fixed line. Distance driven
  backwards must be driven forwards again before it counts.
- Off-track uses the rear axle centre, as PLAN.md says, so a front wheel can cross the line first.
- `command_delay_s` is not used yet. It belongs in `sim/world.py`, with the control loop.

## M2. Camera (2026-12-30)

**Built:** the top-down track texture (`sim/texture.py`), the camera (`sim/camera.py`), the
shared crop and resize step (`car/preprocess.py`) and `tools/camera_sheet.py`.

**Measured** (Linux x86-64, 4 cores)

| Check | Target | Result |
|---|---|---|
| Marker position, 7 places at 3 car poses | within 2 px | worst 0.91 px |
| Marker on the car's left is in the left half | yes | yes |
| Rendering speed on the Mac | 100 fps | 465 and 467 fps, measured later (see M3) |
| Owner check of the 12 views | looks right | approved by the owner |

All 103 tests pass. The owner chose to start M3 before the Mac speed was measured. It was
measured during the M3 owner check, on an Apple M3: two runs of `tools/camera_sheet.py`
gave 465 and 467 frames per second, against the target of 100.

**What failed and why**
- One sample per image row, as PLAN.md describes, made distant lines break up and a 0.12 m
  marker at 2 m vanish, because one row there covers about 0.2 m of floor. Distant rows now
  average up to 32 samples, spaced 0.025 m apart. Lines 0.05 m wide have no holes at any tested
  distance up to 3.5 m. Eight samples in every row was slower (100 fps) and less accurate.
- The first marker test rounded the dot to a whole texture pixel, an error of over 2 image
  pixels close up. The dot is now drawn at its exact position. The 2 px limit did not change.

**Decisions**
- The camera sits 0.17 m ahead of the rear axle (assumed: above the front axle).
- Pixel centres are whole numbers, so the image centre is row 119.5. The crop then sees
  0.12 to 4.1 m ahead, not the 4.7 m in PLAN.md, which uses row 120.
- Line widths, dash lengths and colours are assumptions, in `configs/track.yaml`.
- The outer side of each edge line is on the road edge, so all markings stay inside the world.

**Limitation:** close up, one texture pixel (5 mm) covers about 3 image pixels, so near lines
look slightly uneven.

## M3. Manual driving (2026-12-30)

**Built:** the simulated world with command delay (`sim/world.py`), recording and loading of
runs in the M5 format (`ml/dataset.py`) and the driving window (`tools/play.py`).

**Measured** (Linux x86-64, without a real window)

| Check | Target | Result |
|---|---|---|
| Owner completes a lap and steering feels correct | yes | yes, on the Mac (below) |
| A recorded run loads without errors | yes | yes, 3 of 3 full-lap runs |

All 121 tests pass. A script that only pressed and released keys finished a lap at 0.6 m/s on
seeds 0, 6 and 11, at most 0.066 m from the centre. One control step took about 6 ms of the
50 ms available. This does not show how driving feels to a person.

**Owner check** (Apple M3, 8 cores, macOS 27.0, Python 3.12.15 arm64)

The owner drove three recorded runs in the real window and reported that the steering feels
right. `uv sync` succeeded from this clone, all 121 tests pass and `ruff check` is clean, so
macOS is no longer untested.

| Run | Track seed | Track length | Distance driven | Mean speed | Furthest from centre |
|---|---|---|---|---|---|
| 1 | 0 | 17.45 m | 19.82 m | 0.64 m/s | 0.143 m |
| 2 | 1 | 16.20 m | 26.29 m | 1.08 m/s | 0.387 m |
| 3 | 7 | 17.08 m | 19.50 m | 1.20 m/s | 0.176 m |

Each run covers more than one track length, the last at the car's top speed of 1.2 m/s. `C`
started and stopped recording and printed the saved frame count every time: 619, 488 and 325
frames. Distance driven is the `speed` column summed at the 20 Hz control rate, because the
lap counter is drawn in the window but not written to `log.csv`.

All three runs load back through `load_run` with no missing images and every image 320 x 240,
so the recording format round-trips on macOS as well.

**Run 2 left the road.** The road edge is 0.25 m from the centre and the car reached 0.387 m.
Whether the steering or the driving caused this is not established. The other two runs stayed
inside, including seed 7 at full speed.

**Not explained:** steering reached full lock in all three runs, while the mean steering was
only 0.15 to 0.19 and the sign never changed. The owner reports the feel is right, so nothing
is changed, but if a later milestone needs finer control, `STEER_RATE` is the knob.

**Decisions**
- Keys are on or off, so steering and speed move gradually while a key is held. Steering
  returns to straight when released. Speed is held until slowed down or stopped.
- The window updates at the 20 Hz control rate, so it shows what the network will see.
- `R` and `N` end a recording, because a run must be continuous.
- Images are saved at 320 x 240 as JPEG with quality 95, about 8 kB each.
- A stop command keeps the steering, so the car does not swerve off a bend while braking.

## M4. Automatic driver (2026-12-30)

**Built:** the pure pursuit expert (`sim/expert.py`), which follows the true centre line and is
the teacher for M5 and M6. Driving the other way round, deferred from M1, is now supported:
`sim/world.py` can face the car either way at reset and `sim/laps.py` counts laps in either
direction, so progress that moves the intended way always counts as forward.

**Measured** (Apple M3, macOS 27.0; 50 seeds x 2 directions, 2 laps each)

| Check | Target | Result |
|---|---|---|
| Runs completing 2 laps without leaving the road | 50 of 50, both directions | **100 of 100** |
| Worst centre error over every run | under 0.10 m | **0.0448 m** |
| Worst centre error, counter-clockwise | under 0.10 m | 0.0448 m |
| Worst centre error, clockwise | under 0.10 m | 0.0434 m |
| The same, with 0.15 s of command delay | not required | 100 of 100, worst 0.0479 m |

All 134 tests pass. The acceptance check is `tests/test_expert.py`, not a throwaway script, so
`uv run pytest` reproduces it in about 5 s. A lap takes 15.1 s of simulated time, or 15.4 s
with the delay. Seeds 0 to 49 are used, inside the training range, which is safe because the
expert reads the track instead of learning from it.

**Better than the prototype:** PLAN.md reports never more than 0.05 m from the centre; the
worst here is 0.0448 m without delay and 0.0479 m with 0.15 s of it. The margin to the 0.10 m
limit is more than a factor of two, so no tuning was needed.

**Decisions**
- The look-ahead point is taken along the centre line from the car's own projection onto it,
  so `distance_to_target` in PLAN.md is the straight-line reach to that point, which differs
  from the look-ahead whenever the car is off centre.
- `speed = 1.2 - 0.6 * abs(steering)` is kept as the two absolute values PLAN.md gives, and
  the result is clamped to `max_speed_mps`. They are not written as fractions of the top
  speed, because PLAN.md does not say they should follow it.
- The expert lives in `sim/`, as PLAN.md's layout says, because it reads ground truth. The
  rule that `car/` never imports `sim/` is what makes this the only possible place.
- `left_m` at reset is measured from the way the car faces, so the two directions start on
  opposite sides of the centre line. M5 needs this for its off-centre starts.

**Found:** a first version of the clockwise lap test stepped progress from 9.0 m to 0.5 m on a
10 m track. That wraps forward past the start, which is backwards for a clockwise run, so the
counter was right and the test was wrong. `LapCounter` requires updates less than half a lap
apart, and a test has to respect that too.

## M5. Data generation (2026-12-31)

**Built:** `tools/generate.py`, `tools/inspect_data.py` and the seed ranges in `ml/dataset.py`.

**Measured** (Linux x86-64)

| | Training | Validation |
|---|---|---|
| Frames | 20,000 | 4,000 |
| Tracks (one run each) | 200 | 40 |
| Clockwise frames | 50.0% | 50.0% |
| Steering left / right | 49.6% / 50.4% | 51.7% / 48.3% |
| Mean steering label | -0.001 | +0.005 |
| Steering at its limit | 0.4% | 0.5% |
| More than 0.05 m off centre | 31.5% | 26.3% |
| More than 0.10 m off centre | 5.8% | 6.0% |

Owner check of 50 random images: approved. No training run left the road, so the rule that
drops the last 0.5 s was only used in its test.

**Found and fixed:** `World` reported position errors relative to the counter-clockwise
direction. In clockwise runs the centre error had the wrong sign and the heading error was off
by 180 degrees. M4 was not affected, because it only used the size of the centre error.

**Checks on the labels**
- A test replays runs from their applied steering and asks the expert again at every frame.
  The saved labels match, so they are not shifted in time and do not contain the noise.
- JPEG barely changes the network input: 0.12 of 255 on average, 4 at most, on 400 validation
  images. The network will be trained on JPEG images but drive on uncompressed ones.

**Decisions**
- Runs are 100 frames (5 s) on one track each, so the data covers many tracks and starts. A run
  covers about a third of a lap.
- Every run starts from standstill, so a small share of frames is slow.
- `--split test` does not exist, so the final test tracks cannot end up in the data.
- The data is not in git. The same command and code recreate it.

## Plan change (2026-12-31)

The owner added two milestones between M7 and M8: an evolution experiment (M7A) and a replay
web page (M7B). M6 also saves the network after every epoch, so the page can show progress.
Moving to the real car still waits for the owner's decision (rule 8).

## M6. Model and training (2026-12-31, one check open)

**Built:** PilotNet (`ml/model.py`), training with baselines, early stopping and resume
(`ml/train.py`) and loading of whole datasets (`ml/dataset.py`).

**Measured** (Linux x86-64, 4 CPU cores, run `train-20261231-184135`, commit 49938de)

| Validation error, 4,000 frames on 40 unseen tracks | Huber loss | Mean absolute | RMS |
|---|---|---|---|
| Always steer 0 | 0.01618 | 0.2073 | 0.2601 |
| Always steer the training mean | 0.01619 | 0.2073 | 0.2601 |
| Network, best epoch (12 of 20) | 0.00045 | 0.0146 | 0.0359 |

| Check | Target | Result |
|---|---|---|
| Parameters | 252,219 | 252,219 |
| Overfits 100 images | yes | yes, mean absolute error 0.240 to 0.001 |
| Beats both baselines | clearly | yes, 14 times lower mean absolute error |
| Training runs on `mps` | yes | yes, on the owner's Mac (2027-01-01) |

An epoch took about 30 s. Training stopped by itself after 8 epochs without improvement. A test
shows that an interrupted and resumed run gives exactly the same weights as a full one.

**Where the remaining error is**

| Car speed | Frames | Mean absolute error |
|---|---|---|
| under 0.3 m/s | 101 | 0.138 |
| 0.3 to 0.8 m/s | 253 | 0.044 |
| over 0.8 m/s | 3,646 | 0.009 |

Probable cause: the expert looks further ahead when it drives faster, so the same image has
different correct steering at different speeds. The network only sees the image and cannot know
the speed. It affects the first moments after a start. M7 will show whether it matters.

**Validation loss is below training loss** because training loss is averaged while the network
is still changing during the epoch, and the two sets are different tracks. All validation tracks
are separate from the training tracks, which the loader checks.

**On the owner's Mac** (`mps`, run `train-20270101-230925`, same settings, data generated there): best epoch 16,
validation error 0.0141, against 0.2073 for both baselines. Before the first training step all errors were the same as
here, so the images and the starting weights are too. An epoch took about 9 seconds, here on the processor about 29.

**Decisions**
- Not given in PLAN.md and not tuned: Huber delta 0.1, weight decay 0.01, patience 8, at most 60
  epochs.
- The order of images depends only on the seed and epoch number, which makes resume exact.
- The network before training and after every epoch is kept for the replay page (M7B).
- These errors are for single images. They do not show that the network can drive (M7).

## M7. Driving test (2026-12-31)

The owner approved the video.

**Built:** the camera policy (`car/policy.py`), the control step (`car/drive.py`) and the driving
test (`ml/evaluate.py`), which saves results, paths and a video.

**Measured** (Linux x86-64; validation seeds 10,100 to 10,119, no randomisation, no command
delay; network from run `train-20261231-184135`)

| 20 tracks x 2 directions, 2 laps each | Network | Automatic driver | Untrained network |
|---|---|---|---|
| Tracks finished (target: 16) | **20 of 20** | 20 of 20 | 0 of 20 |
| Runs finished | 40 of 40 | 40 of 40 | 0 of 40 |
| Mean centre error | 0.0104 m | 0.0106 m | 0.0643 m |
| Largest centre error | 0.0495 m | 0.0482 m | 0.2496 m |
| Steering change per control step | 0.0114 | 0.0112 | 0.0000 |

The errors of the untrained network are from the short time before it left the road.

**Is it real?** With its image frozen at the first frame, the trained network finished 0 of 8
tracks, so it does steer by what it sees. The policy only receives the camera frame.

**What this does not show.** The test is easy in several ways: the floor, light and camera are
the same as in training, there is no command delay, and every run starts on the centre line.
M8 tests those. The larger steering errors at low speed (see M6) did not cause a failure here.

**Decisions**
- The tracks were fixed before the first result. They are validation tracks, but not the ones
  used to choose the best epoch.
- A track counts as finished only when both directions are, which is stricter than PLAN.md.
- A run ends when the car leaves the road, so the off-track count is at most 1 per run.
- The speed rule moved from the expert to `car/policy.py`, because both drivers use it.
- The final test tracks were not used. Every use is written to `docs/FINAL_TEST_USES.md`.
- The video shows the first runs and always the worst one. Where H.264 is not available, it is
  written as MPEG-4, which browsers do not play.

## M7A. Evolution experiment (2026-12-31)

**Built:** `ml/evolve.py` and a small network, `TinyNet`, in `ml/model.py`. It sees the same
preprocessed camera image as PilotNet, reduced to 6 x 20 grey values.

**Measured** (Linux x86-64, 4 cores, run `evolve-20261231-211223`, commit c79a54c). 60
generations of 48 cars on 3 tracks each: 8,640 runs in 30 minutes.

| Generation | Best score | Mean score | Runs that finished a lap |
|---|---|---|---|
| 0 | 28.9 | 0.9 | 2 of 144 |
| 5 | 83.6 | 55.5 | 98 of 144 |
| 30 | 91.3 | 75.7 | 120 of 144 |
| 59 | 91.7 | 89.3 | 144 of 144 |

The automatic driver scores about 95 on the same tracks; 100 is the maximum.

**Driving test**, the same 20 validation tracks as M7, both directions, 2 laps

| | Evolved, generation 59 | Best of generation 0 | M6 network | Automatic driver |
|---|---|---|---|---|
| Weights | 977 | 977 | 252,219 | - |
| Tracks finished (target: 16) | **18 of 20** | 1 of 20 | 20 of 20 | 20 of 20 |
| Runs finished | 36 of 40 | 6 of 40 | 40 of 40 | 40 of 40 |
| Mean centre error | 0.0112 m | 0.0380 m | 0.0104 m | 0.0106 m |
| Largest centre error | 0.2472 m | 0.2500 m | 0.0495 m | 0.0482 m |
| Steering change per step | 0.0400 | 0.0855 | 0.0114 | 0.0112 |

All 4 failed runs were on two tracks (10,100 and 10,101), which failed in both directions, so the
evolved car has trouble with certain track shapes rather than failing at random.

Copying the expert gives the better driver: it finishes every track and steers more than 3
times as smoothly. Evolution reaches the target without being shown a correct answer, with a
network about 250 times smaller. The two networks differ in size and in input detail, so this
compares the two complete approaches, not only the two ways of learning.

**What failed and why**
- The first score limited the loss for jerky steering. All good cars were beyond the limit, so
  steering slightly more smoothly earned nothing and the best score stayed at 68.5 for 9
  generations. The loss now uses a square root without a limit.
- With large random starting weights, 52 of 144 runs in generation 0 finished a lap, by bouncing
  between the lines with full steering. This was real driving, not an error in the score. The
  run uses smaller starting weights, so that learning starts from cars that mostly cannot drive.

**Decisions**
- Three starting settings were compared in short runs on training tracks before the final run.
- The two losses add up to less than 1, so driving further always scores more than crashing.
- One evolution with one random seed was run. Another seed may give a different result.
- Rows that `preprocess` removes are no longer rendered in evolution and in the driving test,
  which halves the time per image. A test shows that the network input is identical.

## M7B. Replay web page (2026-12-31)

**Built:** `web/` (plain HTML, CSS and JavaScript) and `tools/build_replay.py`, which packs the
saved runs into one data file. The page plays back recorded drives and simulates nothing.

**Measured** (runs `evolve-20261231-211223` and `train-20261231-184135`, Chromium)

| Check | Result |
|---|---|
| Plays evolution generations and training rounds | yes |
| Shown position against the saved position, 112,580 steps of generations 0, 1, 30 and 59 | largest difference 0.7 mm |
| Shown heading against the saved heading | largest difference 0.001 rad |
| Script errors while using every view and control | none |
| Data size | 7.3 MB |
| Owner check: improvement between generations is visible | passed |

The browser check was a one-time script. The packing of the paths is covered by
`tests/test_build_replay.py`.

**What failed and why**
- The best car of generation 0 looked as good as later ones, because it finishes the first shared
  track. It crashes on the other four. The lists now show the average score and the number of
  tracks finished, instead of the result on one track.

**Decisions**
- The best car of every generation and the network after every training round were not recorded on
  common tracks. The builder drives them on validation tracks 10,200 to 10,204, one lap each. The
  driving tests do not use these tracks.
- The camera view is redrawn in the browser from the recorded position, because saving the images
  would take gigabytes. At four compared positions it matched the simulator's camera by eye.

### Moved to Next.js (2026-12-31)

At the owner's request the page is now a Next.js app with React, TypeScript and Tailwind, ready
for Vercel. It looks and works the same. `lib/` holds the playback logic and the drawing, without
React; `components/` holds the interface.

| Check (production build, Chromium) | Result |
|---|---|
| Shown position against the saved position, all 60 generations, 2,321,809 steps | largest difference 0.7 mm |
| Every view and control used, desktop and phone size | no errors |
| Playback, 48 cars | 60 frames per second |
| Download | 5.4 MB |

**What failed and why:** the first page stopped with an error after choosing shared track 4 or 5
and going back to a view with 3 tracks. Fixed, and covered by a test in `web/lib/player.test.ts`.

**Limits:** the deployment itself was not tested, because it needs the owner's Vercel account.
Every rebuild of the drives adds about 5 MB to the git history, so rebuild only for runs worth
showing.

## M8. Robustness (2027-01-01)

**Built:** other conditions in every run (`configs/randomize.yaml`, `sim/randomize.py`), DAgger
(`tools.generate --driver`, `ml.train --extra`), three network sizes (`ml.train --width`), data
without recovery (`tools.generate --no-recovery`) and larger driving tests (`ml.evaluate --tracks`).

**Acceptance: passed.** The finished model is PilotNet with half the width (`runs/m8-small`). It
was chosen on the validation tracks and then drove the final test tracks once.

| Final test, randomised | Target | Result |
|---|---|---|
| Tracks finished (2 laps, both directions) | at least 18 of 20 | **19 of 20** |
| Runs finished | | 39 of 40 |
| Centre error, mean / largest | | 0.020 m / 0.233 m |

**The failure:** track 20006, counter-clockwise, left the road after 3.2 m. In that run the floor is
light and the contrast low, so the lines are hardly brighter than the floor. The image is also
blurred (1.4 px), the edge of a shadow lies along the road, and commands arrive 0.125 s late. It is
one run, so which of these caused it is not known.

**Ablation** (100 validation tracks, 2 laps, both directions, randomised conditions, PilotNet with
252,219 weights)

| Training data | Randomised | Recovery | DAgger | Frames | Tracks | Runs | Mean error |
|---|---|---|---|---|---|---|---|
| `m8-plain-perfect` | no | no | no | 20,000 | 9 | 53 of 200 | 0.043 m |
| M6 network | no | yes | no | 20,000 | 17 | 87 of 200 | 0.066 m |
| `m8-random-perfect` | yes | no | no | 20,000 | 93 | 192 of 200 | 0.020 m |
| `m8-round0` | yes | yes | no | 20,000 | 98 | 198 of 200 | 0.021 m |
| `m8-round1` | yes | yes | 1 round | 30,000 | 99 | 199 of 200 | 0.020 m |
| `m8-round2` | yes | yes | 2 rounds | 40,000 | 99 | 199 of 200 | 0.020 m |
| `m8-more-expert` | yes | yes | no | 40,000 | 100 | 200 of 200 | 0.020 m |
| Automatic driver (knows the position) | | | | | 100 | 200 of 200 | 0.020 m |

- Randomisation made by far the largest difference.
- Recovery helped a little: 93 to 98 tracks.
- **DAgger showed no benefit here.** 20,000 more frames from the automatic driver did as well as
  20,000 DAgger frames. The first network almost never left the road, so it had few mistakes to
  learn from. Differences of 1 or 2 tracks out of 100 are too small to rank the networks.

**Size** (trained on the same 40,000 frames as `m8-round2`)

| Network | Weights | Tracks | Mean / largest error | Time per image |
|---|---|---|---|---|
| Small (`--width 0.5`) | 63,607 | 100 of 100 | 0.019 m / 0.082 m | 0.9 ms |
| PilotNet | 252,219 | 99 of 100 | 0.020 m / 0.232 m | 1.4 ms |
| Large (`--width 2`) | 1,004,461 | 100 of 100 | 0.020 m / 0.094 m | 3.3 ms |

Time is for preparing and evaluating one image on one core of the cloud machine, the median of three
measurements. All three drive equally well, so the smallest was chosen.

**Limits**
- Every network was trained once, with one random seed. Another seed can change a few tracks.
- The plan gives ranges for camera height, pitch, field of view and delay. The others are
  assumptions, marked in `configs/randomize.yaml`.
- This is robustness inside the simulator. It does not prove that the network drives a real car.

**What failed and why**
- The M6 network, which finished 20 of 20 tracks in perfect conditions, finished 5 of the same 20
  with randomised conditions. It had only learned one floor, one light and one camera position.
- The evolved network finished 0 of 20. It was not trained again.

**To repeat the finished model:**

```bash
R=data/random
uv run python -m tools.generate --split train --frames 20000 --randomize --output $R/train
uv run python -m tools.generate --split val --frames 4000 --randomize --output $R/val
uv run python -m ml.train --data $R --run-dir runs/m8-round0
uv run python -m tools.generate --split train --frames 10000 --randomize \
  --driver runs/m8-round0/best.pt --skip-tracks 1000 --output data/dagger1
uv run python -m ml.train --data $R --extra data/dagger1 --run-dir runs/m8-round1
uv run python -m tools.generate --split train --frames 10000 --randomize \
  --driver runs/m8-round1/best.pt --skip-tracks 2000 --output data/dagger2
uv run python -m ml.train --data $R --extra data/dagger1 data/dagger2 --width 0.5 \
  --run-dir runs/m8-small
```

## M9. Safety and export (2027-01-01)

**Built:** the safety layer (`car/safety.py`, `configs/safety.yaml`), a control step that always uses
it (`safe_control_step`), obstacles and a distance sensor (`sim/obstacles.py`), the stop test
(`tools/obstacle_test.py`) and the ONNX export (`ml/export.py`).

**Acceptance: passed.** All driving is with randomised conditions and the M8 network.

| Check | Target | Result |
|---|---|---|
| ONNX against PyTorch, 500 validation images | less than 1e-4 | largest difference 2.4e-7 |
| Every safety rule has its own test | yes | yes, `tests/test_safety.py` |
| Stops before obstacles on straights | 50 of 50 | **50 of 50**, 0.21 to 0.44 m left |
| ONNX repeats M8, final test tracks | 19 of 20 | **19 of 20**, the same run fails |
| ONNX repeats M8, 100 validation tracks | 100 of 100 | 100 of 100 |

On the validation tracks the paths of both versions differ by at most 0.2 mm.

| Also measured | Result |
|---|---|
| The same stop test without the safety layer | 0 of 50, every obstacle was hit |
| Obstacles at random places, bends included | **45 of 50** |
| 100 validation tracks with the safety layer on, no obstacles | 100 of 100, no false stop |
| Time per image on one core | 0.44 ms (PyTorch: 0.8 ms) |

**What failed and why**
- **Obstacles in bends:** 5 of 50 were hit. The sensor looks straight ahead in a 20 degree cone, so
  in a bend it sees the obstacle only 0.15 to 0.20 m before the car, when about 0.6 m is needed.
- An emergency stop in the very first step crashed the driving test. A new test found it. Fixed.
- `test_dagger_lets_the_network_drive_and_records_what_the_expert_would_do`, from M8, sometimes
  fails. It uses an untrained network with random weights and expects it to steer less than 0.2. In
  4 of 24 tries the network steered up to 0.225. The code is correct. With the owner's approval
  the test now uses a fixed seed. What it checks is unchanged.

**Decisions**
- **Braking value:** the simulated car slows down exponentially and needs `speed * 0.25 s` to stop,
  which is not the constant braking of the plan's formula. With `braking = 2.0 m/s2` and a margin of
  0.15 m the formula covers the real stopping distance at every speed. A test checks this.
- **Speed in the formula:** the car has no speed sensor, so the highest speed commanded in the last
  second is used. This may stop a little early, never late.
- **Steering rate limit:** 10 per second. The network needed at most 8.4 in 120,555 steps, so normal
  driving is not changed.
- The car does not move until the first valid distance reading.
- "Straights": the tracks have no exactly straight parts. The obstacle stands where the road turns
  least in the metre before it, at most 14 degrees.
- **Exporter:** PyTorch's older ONNX exporter is used, because the new one needs `onnxscript`, which
  is not an approved dependency. The older one is deprecated, so a later PyTorch may remove it.

**Limits**
- Sensor, car body and safety values are assumptions until M11. The sensor has no noise.
- The safety layer runs in the same program as the network. If the program hangs, only a separate
  motor cut-off helps (M11, step 2).

### 3D view (2027-01-01)

At the owner's request the page can show every view in 3D, with `three` (approved by the owner). It
uses the same scene and recorded positions as the top view. Cameras: free, follow a car, and the
place of the car's own camera. Cars have their real size.

| Check (production build, Chromium with software rendering) | Result |
|---|---|
| Cars stand at the recorded place and point the right way, car size, steering side | covered by `web/lib/stage.test.ts` |
| Every view and camera used on desktop, free camera on a phone size | no errors |
| The 3D library is loaded only when 3D is opened | yes |

**Limits**
- The frame rate on a real graphics card was not measured, because this machine has none.
- The smoke is decoration. It marks where a car left the road.
- Cars do not collide, because each one drove alone. Cars that overlap the followed one are shown
  transparent, and the driver's view hides the others.

## Ring of distance sensors (2027-01-01)

Requested by the owner, as a base for parking later. **Built:** 12 sensors on an ellipse around the
body (`configs/distance_ring.yaml`, `RingSensor` in `sim/obstacles.py`) and `car/surround.py`, which
works out how far the car can drive on its present curve before its body touches something. The
safety layer itself is unchanged, it only gets a better distance.

**Measured** (ONNX network, randomised conditions, one obstacle on each of 50 validation tracks)

| Obstacle | Wanted | One front sensor | Ring |
|---|---|---|---|
| On straights | stop | 50 of 50 | **50 of 50** |
| Random places, bends included | stop | 45 of 50 | **50 of 50** |
| The same on 50 other tracks | stop | 46 of 50 | **50 of 50** |
| 5 cm beside the road | drive past | 41 of 50 | **50 of 50** |
| The same on 50 other tracks | drive past | not measured | **50 of 50** |

**What failed and why:** with one distance per sensor, the ring stopped for 35 of 50 obstacles beside
the road. A sensor covers 30 degrees and does not say where in it the obstacle is, so the worst
place must be assumed. Sensors that measure several zones separately solve this:

| Zones per sensor | Stops on the road | Drives past beside the road |
|---|---|---|
| 1 | 50 of 50 | 15 of 50 |
| 2 | 50 of 50 | 45 of 50 |
| **4** | 50 of 50 | 50 of 50 |
| 8 | 50 of 50 | 50 of 50 |

4 zones were chosen on the first 50 tracks and confirmed on the 50 others.

**Decisions**
- If any zone gives an invalid reading, the whole reading counts as invalid. Three in a row stop the
  car. This is strict: one broken sensor stops the car.
- `DistanceSensor.read` now gets the steering, because the free distance depends on the curve. One
  stand-in object in `tests/test_safety.py` takes that argument now. No check was changed.
- The single front sensor stays, to compare with (`tools.obstacle_test --front-sensor`).

**Limits**
- For the real car this needs 12 sensors with at least 4 zones each, or one rotating laser scanner.
  Nothing was chosen or bought.
- The corners of the body stick out of the ellipse. There, the free space is up to 6 cm less than
  the reading. The path check accounts for this, but code for parking must do so too.
- **Thin objects can be missed.** The sensors start at different places on the ellipse, so there are
  narrow strips between them that none covers. Objects 6 cm wide or more were seen in all 360
  directions at 0.5, 1 and 1.5 m. A 5 cm object was missed in 4 to 8 of them. Sensors whose views
  overlap would fix this.
- Sensors have no noise, and obstacles do not move. Only the path ahead is checked, because the car
  cannot drive backwards yet.

### Obstacle drives on the web page (2027-01-01)

A third section, "Avoiding obstacles", plays back one lap on each of the 5 showcase tracks with five
obstacles beside the road and one on it. `tools/build_obstacles.py` records the drives and the sensor
readings (14 kB). The sensor rays and the obstacles can be switched off separately. They are shown in
the top view and in 3D, the obstacles also in the camera view.

| Setup (network `m8-small`, normal conditions) | Result on the 5 tracks |
|---|---|
| Ring of 12 sensors | 5 correct stops |
| One front sensor | 1 correct stop, 4 needless stops for obstacles beside the road |
| No safety layer | 5 hits |

Obstacles are placed by fixed random seeds, and the first recording was kept. A test compares every
7th step of the drawn rays with the obstacle positions. Used on desktop and phone sizes in Chromium
without errors.

## M9A Surround sensing (2027-01-01)

**Changed**
- Every sensor now sees 60 degrees in 8 zones, so neighbours overlap by half (96 readings, before 48).
- The simulated sensors calculate the nearest point in each zone exactly. Before, 5 single rays per
  zone could miss thin objects that a real sensor would see.
- `free_space_m` turns the readings into the free space from the **body** for each sensor, and
  `warning_level` into levels 1 to 5, starting at 50, 35, 25, 15 and 8 cm.
- The replay page shows the levels around the car and on a display with centimetres. The newest level
  blinks. A "Slow approach" (0.1 m/s, not part of any result) shows all five levels.

**Results**

| Check | Target | Result |
|---|---|---|
| 2 cm object at 5, 10, 50, 100 cm | seen in all 360 directions | 360 of 360 at every distance |
| Free space, 1,000 random places, obstacles of 16 cm as in all tests | -5 to +1 cm | -1.8 to +0.3 cm |
| The same with random widths from 2 to 16 cm | -5 to +1 cm | 999 of 1,000. One was not seen at all |
| Stops, on straights / at random places | 50 of 50 | 50 of 50 / 50 of 50, and the same on 50 other tracks |
| Drives past obstacles beside the road | 50 of 50 | 50 of 50, and the same on 50 other tracks |
| Levels are easy to understand | owner check | yes |

**Known problem**
- There is a small blind spot at the four corners of the body. An object 2 cm wide can be missed there
  up to about 5 cm from the body, one 4 cm wide up to about 2 cm. Objects 8 cm wide were always seen.
  The target did not say how wide the objects are, so both results are in the table. 16 sensors, or 12
  that see 90 degrees, had no miss in the same 1,000 places.
- The sensors have no noise. A real one is not accurate to 1 cm, and many cannot measure below a few
  centimetres, so level 5 may have to start earlier on the real car.

## M9B Driving backwards (2027-01-01)

**Changed**
- A negative speed means backwards, at most 0.5 m/s (assumed). The automatic driver `ReverseDriver`
  follows the road backwards. In `tools.play`, `B` drives backwards.
- The free path is now calculated from the whole outline of the car. Before, only the front and the
  sides beside it counted. Backwards this matters most, because the front swings out sideways.
- The car must have been told to stand still for 1 s before it changes direction. Until then the
  safety layer watches the side that it may still be rolling to.
- Objects already within the 3 cm side clearance were ignored before, even if the car then turned into
  them. Now they count if the body itself would touch them.
- One front sensor cannot see behind, so the safety layer does not let such a car drive backwards.

**Results** (conditions change in every run)

| Check | Target | Result |
|---|---|---|
| Turning circle backwards, at 0.3 and 0.5 m/s | within 2% | passed for 6 steering values |
| Every safety rule also tested backwards | all | passed |
| Stops before an obstacle behind, random places | 50 of 50 | 50 of 50, and 50 of 50 on other tracks |
| The same on straights | - | 50 of 50 |
| Drives past obstacles beside the road, backwards | - | 50 of 50, and 50 of 50 on other tracks |
| The same obstacles without the safety layer | - | 0 of 50, all hit |
| Forwards again: straights, random places, beside the road | 50 of 50 | 50, 50 and 50 of 50 |

Backwards the car stops 10 to 20 cm before the obstacle. For parking this is too careful: with the
15 cm margin the car could not get close to a parked car. M9C needs a smaller margin at low speed.

**Changed tests:** two tests said that a negative speed becomes 0. They now expect the new limit,
because M9B changes that rule on purpose.

## M9C Evolving to park: forwards (2027-01-01)

Requested by the owner. **Built:** random parking lots and a simulator that moves many cars at once
(`sim/parking.py`), the network and its score (`ml/park.py`), the evolution (`ml/evolve_parking.py`),
the test (`ml/evaluate_parking.py`), and the parking view of the replay page.

**The car** has 278 weights. It sees the 12 distance sensors, its last command, where it is as seen
from the wanted space, and how far it has turned since the start. It controls steering and speed, in
both directions. It does not use the camera or the safety layer. Nobody shows it how to park.

**The evolution** had 300 generations of 240 cars with 8 drives each: 576,000 drives in about 30
minutes. The lots reached full difficulty at generation 98.

**Results** in lots at full difficulty that evolution never used. The best car was chosen among the last
30 generations in 100 other lots.

| 50 lots | Target | Chosen car | Best car of generation 0 |
|---|---|---|---|
| Validation lots | - | 50 of 50 | 2 of 50 |
| **Final lots, used once** | 45 of 50 | **50 of 50** | 2 of 50 |
| of these, right angle | - | 29 of 29 | 0 of 29 |
| of these, slanted | - | 21 of 21 | 2 of 21 |

Parking took 6.3 s on average and 8.1 s at most. Parked means: nothing touched, the whole body inside
the space, within 10 degrees, and standing still for half a second.

**What did not work at first.** All of this was found on training lots.
- The first versions parked only in slanted spaces: 0 of 23 lots at a right angle, although simple fixed
  curves can do it in 20 of 20.
- Changing the method from mixing parents (M7A) to sep-CMA-ES did not solve this, and after 40
  generations it was even behind (average score 29 instead of 42). The changes below did. The two
  methods were not compared again afterwards, so it is open which one is better here.
- The cars were told the direction to the goal. They learned to drive straight at it and arrived
  diagonally. Now they only know where they are as seen from the space.
- The score hardly punished standing crooked. Now one radian still to turn counts like 0.3 m.
- Lots that became harder at a fixed speed were too fast. Now they get harder only after the car in the
  middle of the population parks in 6 of 8 lots, and the easy lots start the car on a good way in,
  close to the space. This is the only hint about how to park.

**Limits**
- The car knows its place exactly, and the sensors have no noise. Errors must be added before a real car.
- Only parked cars can be hit. There are no kerbs or walls, and the other free spaces may be crossed.
- This is one evolution with one seed. Another seed could turn out differently.

## M9C Evolving to park: backwards (2027-01-01)

The car drives past the space, stops, and reverses into it.

| 50 lots | Target | Chosen car | Best car of generation 0 |
|---|---|---|---|
| Validation lots | - | 50 of 50 | 0 of 50 |
| **Final lots, used once** | 45 of 50 | **50 of 50** | 0 of 50 |
| of these, right angle | - | 22 of 22 | 0 of 22 |
| of these, slanted | - | 28 of 28 | 0 of 28 |

Parking took 9.4 s on average and 11.4 s at most, and nothing was touched. The evolution had 151
generations of 240 cars with 16 drives each (579,840 drives). It was planned for 600 generations and
stopped by hand, because the cars had been parking in all lots at full difficulty for about 40 of them.

**What was needed.** The settings for forwards got stuck: no car ever drove past the space first. It took
about a dozen attempts, all judged on training lots. What made the difference:
- **Score:** the straight distance makes driving past the space look like a mistake. Now the score counts
  the shortest way that a car can drive (Reeds and Shepp, 1990, in `ml/shortest_way.py`), by the place
  where a good way changes direction. This is a hint about how to park, as are the easy starts.
- **Easy starts:** they now move out gradually, and the car is already rolling as it would be there.
- **Spread of the children:** it grew until nearly all of them were broken and the population forgot how to
  park. It is now limited to 0.2. Children that parked went from about 300 to over 1,600 of 3,840.
- **One network for every move.** At the same place the car must first drive forwards and later backwards.
  With the first drive done for it, a network that was stuck parked in 92 to 97 of 100 lots at full
  difficulty. So one network drives until the car stops, and a second one does the rest (556 weights).
- **One thing after the other:** first getting into the space, then the drive past it.

The attempts were not repeated one by one with other seeds, so the share of each change is not measured.
Cars that park forwards have one network and are unchanged: 50 of 50 validation lots after all changes.

**Limits:** the same as for forwards. The forwards evolution was not repeated with the new settings.

## M9C Parking with the errors of a real car (2027-01-01)

Until now, a parking car knew its place exactly and its sensors were perfect. `--errors` adds what
`configs/parking_errors.yaml` lists, different in every lot: the space is up to 3 cm and 3 degrees from
where the car thinks it is, 1 cm sensor noise, up to 0.15 s delay, slower or faster steering, wheels up
to 2 degrees off, and up to 15% wrong speed. **These sizes are assumed, nothing was measured.** Delay,
steering and wheel angle have the ranges of M8.

| 50 validation lots, parked | Without errors | With errors |
|---|---|---|
| Forwards, evolved without errors | 50 | **4** |
| Forwards, evolved with errors | 50 | **48** |
| Backwards, evolved without errors | 50 | 25 |

No forwards car touched anything. The evolution with errors had 300 generations of 240 cars with 8
drives each, and the errors grew with the difficulty of the lots. The final lots were not used for this.

Backwards and sideways still have to be evolved with errors.

## M9C Evolving to park: sideways (2027-01-01)

The car drives past the space, reverses into it between two parked cars, and drives forwards to stand
straight. The space is 4 to 8 cm wider than the car, which must be completely inside.

| 50 lots | Target | Chosen car | Best car of generation 0 |
|---|---|---|---|
| Validation lots | - | 49 of 50 | 0 of 50 |
| **Final lots, used once** | 45 of 50 | **48 of 50** | 0 of 50 |

In the two final lots where it did not park, it touched a parked car. Parking took 9.9 s on average and
15.8 s at most. The evolution had 448 generations of 240 cars with 16 drives each (1,720,320 drives).

**What was needed beyond backwards**
- A third network for the last move (834 weights). With two, cars stopped in the space slightly crooked.
- The drive past the space must be practised earlier. Its turning point comes sooner on the way, so the
  lots were stuck at difficulty 0.58. `near_until` was changed from 0.6 to 0.45 **during the run**, which
  was continued from generation 241. Backwards used 0.6. Full difficulty came at generation 326.

**Limits:** the same as for the other ways. This is one run with one seed and a change in the middle, so
it is open how reliably a new run from the start gets there.

## M9C Reliability: how often the cars really fail, and the guard (2027-01-01)

50 lots say little about safety. On 2,000 new lots each (seeds 12,000-13,999, no guard):

| Car | Parked | Touched a car |
|---|---|---|
| Forwards | 2,000 | 0 |
| Backwards | 1,998 | 0 |
| Sideways | 1,971 | **13** |
| Forwards with real-car errors, evolved with them | 1,926 | 0 |
| Backwards with real-car errors, evolved without | 1,149 | 25 |
| Sideways with real-car errors, evolved without | 866 | 145 |

The owner then set rules for reliability (PLAN.md, M9C) and had the idea to refuse tight spaces.

**The guard** (`car/parking_guard.py`) lowers the speed so that the car can always stop 1.5 cm before
anything it could reach. Random networks, which drive wildly, found four mistakes in the first versions:
- The sensors have blind spots at the corners and between the front sensors. So close things are
  remembered, and only forgotten when the car has driven on.
- The wheels still follow older commands. So all angles they may have are checked.
- The car rolls on after a command to stop, and may be faster than told. Both are counted.
- New steering while rolling changes the way that was checked. So the old steering is held if needed.

Result: 9,000 drives of random networks with real-car errors, 3,000 for each way: **0 touched anything**.
The old cars park less often with the guard, above all sideways, so they must evolve with it.

**Limits:** parked cars that stand still, perfect knowledge of how far the car has driven, and sensors
with 1 cm noise that never fail. None of this was measured on a real car.

## M9C Reliability: finding the space and trying again (2027-01-01)

**Finding the space** (`car/space_finder.py`). With up to 3 cm error in where the space is, even a perfect
driver ends completely inside a sideways space in only 85% of lots. The car now corrects this error with
the parked cars that it sees along the row. Sideways, the error along the lane falls from 2.8 cm to 1.0 cm
(not exceeded in 90% of 400 lots). Slanted spaces improve less, as the corners of slanted cars are hard to
measure, but those spaces have more room. The painted lines cannot be seen with distance sensors.

**Trying again** (`car/second_try.py`). A car that is stuck drives back the way it came and tries again.

Forwards, with real-car errors and the guard, the same 1,000 new lots (seeds 30,000-30,999):

| Forwards | Parked | Touched a car |
|---|---|---|
| Guard only | 959 | 0 |
| and finding the space | 982 | 0 |
| and up to three tries | **989** | 0 |

The rule is 990 of 1,000 on 3,000 lots, so this is not enough yet. The car had not evolved with the new
parts. These lots were used to compare versions, so the final test needs other ones.

**Sideways** (run `park-sideways-errors-20270101-144239`, 84 generations with guard, errors and space finder, no touches):
97.4% parked on 2,000 new lots (seeds 30,000-31,999) with up to three tries, 0 touched a car. Why the others fail:

- Not because of short spaces: the shortest fifth of the spaces failed in 15 of 400 lots, the longest in 13 of 400.
- Few parked cars to measure from: 1.4% failed with both direct neighbours, 4.3% with one, 9.5% with none.
  But refusing the unsure spaces only lowers the failures from 2.8% to about 2.2%, and refuses a third.
- With the exact place given, 99.0% parked (1,000 lots, seeds 32,000-32,999), against 97.0% without.
- The car stops crooked: up to 3.9 degrees in 90% of the lots, away from where it thinks the space is.
  A car that stopped exactly there would be inside in 99.6% of the lots.

So `configs/tune_parking.yaml` gives more points for standing exactly in the middle and straight. The rule stays the same.

**The car judges by itself** whether it has parked, from where it believes the space is. Before, the simulator told
it, which a real car does not have. With this stricter check, up to three tries, guard, errors and space finder,
on 1,000 new lots (seeds 32,000-32,999):

| Car | Parked | Touched a car |
|---|---|---|
| Forwards (`park-forwards-errors-20270101-133011`) | 983 | 0 |
| Backwards (`park-backwards-errors-20270101-120008`, evolved without the guard) | 995 | 0 |
| Sideways (`park-sideways-errors-20270101-163906`, fine-tuned) | 965 (without spare room) | 0 |

Sideways was tested before the car had to leave 1 cm of room to every line, the other two after it. These lots compare
versions. The test of the owner's rule needs 3,000 other ones.

## M9D. Project history on the web page

The page now has two new parts: **Project history**, a timeline with one page for every run, and **Compare**.

- The words are in `docs/history.yaml`. `tools/build_history.py` takes every number from the files in `runs/`.
  Those files are not in git, so a run whose files are missing keeps the numbers that the page already has.
- Each parking run has about seven generations to watch, with ten cars each. The curves cover every generation,
  with at most 150 points. Showing all 1.7 million drives of the sideways evolution is not possible on a page.
- Scores are only drawn together if they were counted in the same way, and test results only share a row if the
  test was the same. Runs count points differently, for example since the fine-tuning.
- To make the parking runs comparable, `ml.evaluate_parking --new-lots` tests each of them with the same
  errors, guard, space finder, lots and number of tries, even if the run evolved without them.

All finished parking runs in that test (1,000 lots, seeds 32,000-32,999, up to three tries). None touched a car:

| Run | Parked |
|---|---|
| Forwards, evolved in the perfect world | 157 |
| Backwards, evolved in the perfect world | 597 |
| Sideways, evolved in the perfect world | 244 |
| Forwards with real-car errors | 981 |
| Forwards with the guard | 983 |
| Backwards with real-car errors | 995 |
| Sideways with guard and space finder | 910 |
| Sideways, fine-tuned | 926 |

So practising with the errors matters most. For forwards, practising with the guard made no clear difference
(981 and 983). For sideways, 926 is the number to beat: the 965 above was measured without the spare room.

### Sideways: practice in hard lots

Run `park-sideways-errors-20270101-174816`, started from the fine-tuned car, 50 generations, no touches. Half of the
lots of every generation are ones in which many cars failed before, and the car must leave 1 cm to every line.
The car was chosen in lots 11,000-11,599. In the same 1,000 new lots as above (seeds 32,000-32,999):

| Sideways | Parked | Outside | Stuck | Touched a car |
|---|---|---|---|---|
| Fine-tuned (before) | 926 | 21 | 50 | 0 |
| Practised in hard lots | **986** | 9 | 5 | 0 |

979 of them parked at the first try. The fine-tuned car also ran out of time in 1 lots. So the failures fell from 74 to 14. The rule allows 10 of 1,000, so it is not reached
yet. The curve hardly rose during the run, because the lots were chosen to be hard. Only the test shows the progress.
Forwards and backwards now get the same practice.

### Sideways: when the car is not sure where the space is

The 1,000 lots above were a little lucky. In 3,000 lots (seeds 32,000-34,999) the same car parks in 2,933, which is 97.8%,
and touches nothing. In 1,000 of them (34,000-34,999) nearly all failures have one cause: the car drives well, but is
2 to 3 cm wrong about how deep the space is. It depends on how many parked cars it could measure before reversing:

| Parked cars measured | Lots | Not parked |
|---|---|---|
| 0 | 65 | 21.5% |
| 1 | 383 | 7.0% |
| 2 or more | 2,552 | 1.0% |

So now a car that parks sideways refuses a space if it measured fewer than two parked cars before reversing
(`least_cars` in `configs/space_finder.yaml`, used with `--refuse`). In the same 3,000 lots:

| Refused | Accepted | Parked | Stopped, not parked | Touched a car |
|---|---|---|---|---|
| 479 (16.0%) | 2,521 | 2,496 (99.0% of the accepted) | 25 | 0 |

This is just at the limit of 1 in 100, and the limit of two cars was chosen in these same lots. So the final test needs
new lots, and the car needs to get a little better first. The other ways do not refuse: forwards would have
refused 51.5% and still parked in only 98.8%, and backwards does not need it.

### Forwards: practice in hard lots

Run `park-forwards-errors-20270101-192453`, started from the car that evolved with the guard, 50 generations with the settings
of `configs/tune_parking.yaml`, no touches. Chosen in lots 11,000-11,599, tested in seeds 32,000-32,999 with up to three
tries, without refusing:

| Forwards | Parked | Touched a car |
|---|---|---|
| Before | 983 | 0 |
| Practised in hard lots | **998** | 0 |

992 parked at the first try. The other two stood partly outside the lines.

### Backwards: practice in hard lots

Run `park-backwards-errors-20270101-202227`, started from the car that evolved without the guard, 50 generations
with the settings of `configs/tune_parking.yaml`, no touches. Chosen and tested like forwards:

| Backwards | Parked | Touched a car |
|---|---|---|
| Before | 995 | 0 |
| Practised in hard lots | **998** | 0 |

All of them parked at the first try. The other two stood partly outside the lines. A difference of 3 in 1,000 can be chance.

### A mistake in the space finder

Sideways practised for 50 more generations (100 in total), which changed little: 2,580 of 2,605 accepted lots of
the 3,000 from above, 99.04% instead of 99.01%. So the last failures were looked at one by one. In 8 of 25, the car had
measured a parked car in an empty space. Every such reading was exactly 0.600 m. The simulator looks no farther
than this, so it means "nothing seen", but `car/space_finder.py` took it for a car at that distance. It moved the space by up
to 6 cm. Now such readings are ignored (`range_m`), and a test makes sure that no car is measured in an empty space.

| Same lots as before | Before | After |
|---|---|---|
| Sideways, 3,000 lots, may refuse | 2,580 of 2,605 (99.04%) | 2,584 of 2,601 (**99.35%**) |
| Forwards, 1,000 lots | 998 | 998 |
| Backwards, 1,000 lots | 998 | 998 |

Nothing was touched. All tables above this point, and the tests in lots 32,000-32,999 on the web page, were measured before
this correction. In most of the sideways failures that remain, the car could only measure parked cars on one side of the space.

### The final check of the three ways

3,000 accepted lots for each way from seed 40,000 on, which nothing had used before. With the errors of a real car, the guard, the
space finder and up to three tries. Each car drove them once (`docs/FINAL_TEST_USES.md`).

| Way | Parked | Not parked (at most 30) | Touched (0) | Refused |
|---|---|---|---|---|
| Forwards | 2,989 of 3,000 (99.6%) | 11 | 0 | 0 |
| Backwards | 2,992 of 3,000 (99.7%) | 8 | 0 | 0 |
| Sideways | 2,970 of 3,000 (99.0%) | 30 | 0 | 495 of 3,495 (14.2%) |

All three pass. **Sideways has no margin:** it used all 30 failures that the rule allows. Its true rate may well be a little below
99%. In all failures the car stood still without touching anything.

Limits of this result: the sizes of the simulated errors are assumptions, and the car knows exactly how far it has driven. A real car
has to measure that, for example with encoders on the wheels. Both must be measured in M11, and the cars trained again if they differ.

### One car for all three ways

`ml/one_car.py` is one car with the three networks (1,946 weights together, `models/parking_car.npz`). `car/parking_way.py` chooses the
way from the direction of the space: beside the lane sideways, slanted the way that fits the slant, and at a right angle
backwards, unless it was told otherwise. A wish that does not fit the space is refused. In the test, all kinds of spaces are
mixed, a third of the lots made for each way. Right-angle spaces that were made for forwards are then parked backwards.

| Mixed lots | Parked | Touched | Refused |
|---|---|---|---|
| First test, from seed 35,000 | 997 of 1,000 | 0 | 54 |
| **Final test, from seed 50,000** | **2,983 of 3,000 (99.4%)** | **0** | 164 of 3,164 (5.2%) |

By kind in the final test: beside the lane 890 of 896, right angle 1,068 of 1,074, slanted backwards 527 of 528, slanted
forwards 498 of 502. Forwards at a right angle was not part of this test, because the car never chooses it by itself. The car
knows the kind of space it was told. Recognising the kind from sensors alone is not solved here.

### Experiment: one network for all three ways

`ml/one_network.py`, run `one-network-20270101-225755`. One network with 64 neurons (1,858 weights) instead of three sets of small
ones. It is also told the way and the number of the move. It copied the finished car: in the first round that car drove, in five
more rounds the new network drove and the finished car showed what it would have done there (DAgger). 1,600 training lots in every
round, 8 minutes in total. The last round was tested, in lots that neither car had driven. The rule was set before: it must beat the
car with three networks, or that car stays.

| Same mixed lots, from seed 36,200 | Parked | Touched | Refused |
|---|---|---|---|
| Three networks | **2,979 of 3,000 (99.3%)** | 0 | 139 |
| One network | 2,969 of 3,000 (99.0%) | 0 | 133 |

It did not beat it, so the car with three networks stays. 18 lots defeated both.

Here DAgger was essential: after only copying the finished car's own drives, the network parked in 33 of 400 lots, after one round of
corrections in 384. For following a track it had shown no benefit (M8). A difference is that almost no network left the road there.
This does not contradict M9C, where evolving a single network failed: copying a car that can already do it is easier than finding it out.
