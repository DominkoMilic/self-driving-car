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
