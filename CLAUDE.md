# Self-driving mini RC car

The full brief is `PLAN.md`. Read it before writing code. Its section 2 rules always apply.

**Current milestone:** none running. M9, the 3D view of the web page the ring of distance sensors and the obstacle drives on the page are done.
Still open from M6: training on `mps`, on the owner's Mac.

## Commands

```bash
uv sync                  # install the locked environment
uv run ruff check .      # lint
uv run ruff format .     # format
uv run pytest            # test
uv run python -m tools.camera_sheet   # camera views and rendering speed
uv run python -m tools.play           # drive with the keyboard
uv run python -m tools.generate --split train --frames 20000   # writes data/train
uv run python -m tools.generate --split val --frames 4000       # writes data/val
uv run python -m tools.inspect_data data/train                  # writes runs/inspect/
uv run python -m ml.train                                       # writes runs/train-<time>/
uv run python -m ml.evaluate runs/train-<time>/best.pt          # writes runs/eval-<time>/
uv run python -m ml.export runs/train-<time>/best.pt           # writes best.onnx next to it
uv run python -m tools.obstacle_test runs/train-<time>/best.onnx --randomize   # stop test
uv run python -m ml.evolve                                      # writes runs/evolve-<time>/
uv run python -m tools.build_replay                             # writes web/public/replay/
uv run python -m tools.build_obstacles runs/train-<time>/best.onnx   # obstacle drives for the page

cd web && npm ci         # replay page: install
npm run dev              # open http://localhost:3000
npm run lint && npm run typecheck && npm test && npm run build
```

Run scripts as modules from the repository root, e.g. `uv run python -m tools.play`.

## Working rules

- One milestone at a time, in order. Stop at each **Owner check**.
- Report only measured results. Never lower a target, change an evaluation seed or edit
  a test to get a pass.
- At the end of a milestone: update `docs/LOG.md` and the line above, then commit.
- One branch per piece of work, named `feat/what-was-done`, merged into `main` in order.
- Ask before pushing (the GitHub repository is public) and before adding a dependency.
- `ml.evaluate --final-test REASON` uses the final test tracks. Only for a finished model.
- No hardware code (`car/real.py`) until the owner starts M11.

## Conventions

- SI units and radians in code. Names carry the unit: `height_m`, `max_steer_rad`.
- Degrees only in `configs/*.yaml`, in keys ending in `_deg`. `car/config.py` converts them.
- World frame: x right, y up, heading counter-clockwise from +x.
- Car frame: x forward, y left, origin at the centre of the rear axle.
- `steering` is in [-1, 1] and **positive means left**. `speed` is in m/s, never negative.
- Images are RGB `uint8`, height x width x 3.
- On a real car, always drive with `safe_control_step`, never `control_step`.
- `car/` never imports from `sim/` (checked by a test).
- Images are cropped and resized only in `car/preprocess.py`.
- Windows and keyboard input go through `pygame`, never OpenCV.
- Plain functions, small classes, type hints. No frameworks in the Python code.
- `web/` is Next.js with TypeScript and Tailwind. It plays back recorded drives and never simulates.
