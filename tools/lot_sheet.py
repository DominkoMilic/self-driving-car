"""Draw random parking lots to check the map.

Usage: uv run python -m tools.lot_sheet [--difficulty 1]      (writes runs/lot_sheet.png)

Green: where the car should stand, with an arrow for its direction. Yellow: where it starts.
"""

import argparse
from pathlib import Path

import numpy as np

from car.config import CONFIG_DIR, ParkingConfig, load_config
from sim.parking import CAR_HALF_LENGTH_M, CAR_HALF_WIDTH_M, CAR_MIDDLE_M, WAYS, Lot, generate_lot

COLUMNS = 4
FIRST_SEED = 0


def draw_lot(axes, lot: Lot) -> None:
    from matplotlib.patches import Rectangle

    def box(x, y, heading, half_length, half_width, **look) -> None:
        corner = (x - half_length, y - half_width)
        size = (2 * half_length, 2 * half_width)
        angle = np.degrees(heading)
        axes.add_patch(Rectangle(corner, *size, angle=angle, rotation_point=(x, y), **look))

    for b in lot.spaces:
        box(b.x_m, b.y_m, b.heading_rad, b.half_length_m, b.half_width_m, fill=False, ec="white")
    for b in lot.parked:
        box(b.x_m, b.y_m, b.heading_rad, b.half_length_m, b.half_width_m, fc="#8a9094")
    for (x, y, heading), colour in ((lot.start, "#ffcf1f"), (lot.goal, "#4caf50")):
        dx, dy = np.cos(heading), np.sin(heading)
        middle = (x + CAR_MIDDLE_M * dx, y + CAR_MIDDLE_M * dy)
        box(*middle, heading, CAR_HALF_LENGTH_M, CAR_HALF_WIDTH_M, fc=colour)
        axes.arrow(x, y, 0.12 * dx, 0.12 * dy, head_width=0.06, color="black")
    axes.set(xlim=(-1.4, 1.2), ylim=(-1.0, 1.0), xticks=[], yticks=[], aspect="equal")
    axes.set_facecolor("#505354")
    axes.set_title(f"{lot.way}, {lot.kind}, lot {lot.seed}", fontsize=10)


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--difficulty", type=float, default=1.0)
    parser.add_argument("--output", type=Path, default=Path("runs/lot_sheet.png"))
    args = parser.parse_args()
    config = load_config(ParkingConfig, CONFIG_DIR / "parking.yaml")
    figure, rows = plt.subplots(len(WAYS), COLUMNS, figsize=(16, 10), layout="constrained")
    for way, row in zip(WAYS, rows, strict=True):
        for seed, axes in enumerate(row, FIRST_SEED):
            draw_lot(axes, generate_lot(seed, way, config, args.difficulty))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=90)
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
