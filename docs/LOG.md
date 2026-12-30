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
| Rendering speed on the Mac | 100 fps | **not measured**; 253 to 325 fps here |
| Owner check of the 12 views | looks right | approved by the owner |

All 103 tests pass. The owner chose to start M3 before the Mac speed is measured.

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

## M3. Manual driving (2026-12-30, waiting for the owner)

**Built:** the simulated world with command delay (`sim/world.py`), recording and loading of
runs in the M5 format (`ml/dataset.py`) and the driving window (`tools/play.py`).

**Measured** (Linux x86-64, without a real window)

| Check | Target | Result |
|---|---|---|
| Owner completes a lap and steering feels correct | yes | **waiting** |
| A recorded run loads without errors | yes | yes, 3 of 3 full-lap runs |

All 121 tests pass. A script that only pressed and released keys finished a lap at 0.6 m/s on
seeds 0, 6 and 11, at most 0.066 m from the centre. One control step took about 6 ms of the
50 ms available. This does not show how driving feels to a person.

**Decisions**
- Keys are on or off, so steering and speed move gradually while a key is held. Steering
  returns to straight when released. Speed is held until slowed down or stopped.
- The window updates at the 20 Hz control rate, so it shows what the network will see.
- `R` and `N` end a recording, because a run must be continuous.
- Images are saved at 320 x 240 as JPEG with quality 95, about 8 kB each.
- A stop command keeps the steering, so the car does not swerve off a bend while braking.
