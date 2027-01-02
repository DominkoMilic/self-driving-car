// The shape of a parking lot, drawn in the same way as a track.
import type { Pose } from "./replay.ts";
import { trackShape, type Point, type TrackShape } from "./track.ts";
import type { LotBox, LotData, Road } from "./types.ts";

const LINE_M = 0.012;
const MARGIN_M = 0.25;

/** The four corners of a box, moved in by `inset` metres on every side. */
export function cornersOf([x, y, heading, halfLength, halfWidth]: LotBox, inset = 0): Point[] {
  const [cos, sin] = [Math.cos(heading), Math.sin(heading)];
  return [[1, 1], [-1, 1], [-1, -1], [1, -1]].map(([a, b]): Point => {
    const [forward, left] = [a * (halfLength - inset), b * (halfWidth - inset)];
    return [x + forward * cos - left * sin, y + forward * sin + left * cos];
  });
}

const known = new WeakMap<LotData, TrackShape>();

/** The white lines around the spaces, those of its road, and the square of floor that holds them. */
export function lotShape(lot: LotData, road?: Road): TrackShape {
  let shape = known.get(lot);
  if (shape) return shape;
  const pieces = lot.spaces.flatMap((space) => {
    const [outer, inner] = [cornersOf(space, -LINE_M / 2), cornersOf(space, LINE_M / 2)];
    return outer.map((corner, i): Point[] => {
      const next = (i + 1) % 4;
      return [corner, outer[next], inner[next], inner[i]];
    });
  });
  if (lot.site && road) pieces.push(...trackShape(lot.site.track, road).pieces);
  const points = pieces.flat();
  const range = (k: 0 | 1) => {
    const values = points.map((p) => p[k]);
    return [Math.min(...values), Math.max(...values)];
  };
  const [[x0, x1], [y0, y1]] = [range(0), range(1)];
  const size = Math.max(x1 - x0, y1 - y0) + 2 * MARGIN_M;
  shape = { pieces, bounds: { x: (x0 + x1) / 2, y: (y0 + y1) / 2, size } };
  known.set(lot, shape);
  return shape;
}

/** Where a parked car stands. `middle` is how far its middle is ahead of the rear axle. */
export function parkedPose([x, y, heading]: LotBox, middle: number): Pose {
  return {
    x: x - middle * Math.cos(heading),
    y: y - middle * Math.sin(heading),
    heading, steering: 0, step: 0, done: true,
  };
}
