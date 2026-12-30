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
