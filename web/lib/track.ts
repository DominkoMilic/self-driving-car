import type { Road, TrackData } from "./types.ts";

export type Point = [number, number];
export type Square = { x: number; y: number; size: number };

export type TrackShape = {
  /** The white markings, as small four-sided pieces. */
  pieces: Point[][];
  /** The square of floor that holds the whole track. */
  bounds: Square;
};

const known = new WeakMap<TrackData, TrackShape>();

export function trackShape(track: TrackData, road: Road): TrackShape {
  let shape = known.get(track);
  if (!shape) known.set(track, (shape = buildShape(track, road)));
  return shape;
}

function buildShape(track: TrackData, road: Road): TrackShape {
  const n = track.points.length / 2;
  const center: Point[] = [];
  const along = [0];
  for (let i = 0; i <= n; i++) {
    center.push([track.points[2 * (i % n)] / 1000, track.points[2 * (i % n) + 1] / 1000]);
    if (i) {
      const [a, b] = [center[i - 1], center[i]];
      along.push(along[i - 1] + Math.hypot(b[0] - a[0], b[1] - a[1]));
    }
  }
  const normals: Point[] = center.map((_, i) => {
    const a = center[(i - 1 + n) % n];
    const b = center[(i + 1) % n];
    const length = Math.hypot(b[0] - a[0], b[1] - a[1]);
    return [-(b[1] - a[1]) / length, (b[0] - a[0]) / length];
  });
  const total = along[n];

  /** Point at a distance along the centre line and an offset to its left. */
  const at = (distance: number, left: number): Point => {
    const d = ((distance % total) + total) % total;
    let i = Math.min(Math.floor((d / total) * n), n - 1);
    while (along[i] > d) i--;
    while (along[i + 1] < d) i++;
    const f = (d - along[i]) / (along[i + 1] - along[i]);
    const mix = (values: Point[], k: 0 | 1) => values[i][k] + (values[i + 1][k] - values[i][k]) * f;
    return [mix(center, 0) + mix(normals, 0) * left, mix(center, 1) + mix(normals, 1) * left];
  };

  const pieces: Point[][] = [];
  const strip = (from: number, to: number, left: number, right: number, count: number) => {
    for (let i = 0; i < count; i++) {
      const a = from + ((to - from) * i) / count;
      const b = from + ((to - from) * (i + 1)) / count;
      pieces.push([at(a, left), at(b, left), at(b, right), at(a, right)]);
    }
  };
  const outer = road.width / 2;
  strip(0, total, outer, outer - road.edge, n);
  strip(0, total, road.edge - outer, -outer, n);
  const dashes = Math.round(total / (road.dash + road.gap));
  const period = total / dashes;
  const dash = (period * road.dash) / (road.dash + road.gap);
  for (let i = 0; i < dashes; i++) {
    strip(i * period, i * period + dash, road.center / 2, -road.center / 2, 5);
  }

  const xs = center.map((p) => p[0]);
  const ys = center.map((p) => p[1]);
  const [x0, x1] = [Math.min(...xs), Math.max(...xs)];
  const [y0, y1] = [Math.min(...ys), Math.max(...ys)];
  const size = Math.max(x1 - x0, y1 - y0) + 2 * road.width;
  return { pieces, bounds: { x: (x0 + x1) / 2, y: (y0 + y1) / 2, size } };
}

export function fillPieces(g: CanvasRenderingContext2D, pieces: Point[][]): void {
  g.beginPath();
  for (const piece of pieces) {
    piece.forEach(([x, y], i) => (i ? g.lineTo(x, y) : g.moveTo(x, y)));
    g.closePath();
  }
  g.fill();
}
