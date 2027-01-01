// Distance levels around the car, like the parking aid of a real car. The free space was
// calculated by the simulator's sensors and is only played back here.
import type { Replay } from "./replay.ts";
import type { Point } from "./track.ts";
import type { Drive, ObstacleDrive, ObstacleMeta } from "./types.ts";

/** Level 1 (far) to level 5 (very close). */
export const LEVEL_COLOURS = ["#4caf50", "#b5cc34", "#ffcf1f", "#f5821f", "#e5262b"];
/** Blinks per second. Never more than 3, which can be harmful to some people. */
export const LEVEL_BLINKS = [1, 1.4, 1.8, 2.3, 2.9];
const ON_PART = 0.6;
const SLICE_GAP_RAD = 0.035;
const ARC_POINTS = 8;

/** Free space in metres that one sensor sees, and its level. Level 0: nothing is near. */
export type Warning = { space: number; level: number };

export const levelAt = (space: number, limits: number[]): number =>
  limits.filter((limit) => space <= limit).length;

/** One warning per sensor, or an empty list for drives without a parking aid. */
export function warningsOf(replay: Replay, drive: Drive, time: number): Warning[] {
  if (!replay.obstacles || !replay.setupOf(drive)) return [];
  const { limits } = replay.obstacles.meta.aid;
  const { step } = replay.pose(drive, time);
  return replay.spaces(drive as ObstacleDrive, step).map((space) => ({ space, level: levelAt(space, limits) }));
}

/** Every level up to the current one is lit, and the newest one blinks. `clock` is in seconds. */
export function isLit(level: number, current: number, clock: number): boolean {
  if (level > current) return false;
  return level < current || (clock * LEVEL_BLINKS[level - 1]) % 1 < ON_PART;
}

/** Seen from the middle of the car, the place in a direction that has this space to the body. */
export function atSpace(angle: number, space: number, halfLength: number, halfWidth: number): Point {
  let [near, far] = [0, halfLength + halfWidth + space];
  for (let i = 0; i < 30; i++) {
    const middle = (near + far) / 2;
    const x = Math.max(Math.abs(middle * Math.cos(angle)) - halfLength, 0);
    const y = Math.max(Math.abs(middle * Math.sin(angle)) - halfWidth, 0);
    if (Math.hypot(x, y) < space) near = middle;
    else far = middle;
  }
  return [near * Math.cos(angle), near * Math.sin(angle)];
}

/**
 * The outline of every level of every sensor, forward and left of the rear axle. An object of
 * level 3 really stands in the band of level 3.
 */
export function aidBands({ angles, limits, body }: ObstacleMeta["aid"]): Point[][][] {
  const [forward, halfLength, halfWidth] = body;
  const half = Math.PI / angles.length - SLICE_GAP_RAD;
  const arc = (angle: number, space: number): Point[] =>
    [...Array(ARC_POINTS).keys()].map((i) => {
      const [x, y] = atSpace(angle + half * ((2 * i) / (ARC_POINTS - 1) - 1), space, halfLength, halfWidth);
      return [x + forward, y];
    });
  return angles.map((angle) =>
    limits.map((limit, i) => {
      const inner = (limits[i + 1] ?? 0) + 0.008; // a thin line between two levels
      return [...arc(angle, inner), ...arc(angle, limit).reverse()];
    }),
  );
}

const SIDES = [
  "ahead", "front left", "left, towards the front", "left", "left, towards the back", "back left",
  "behind", "back right", "right, towards the back", "right", "right, towards the front", "front right",
];

/** In words, for the sensor that sees the nearest thing. */
export function describe(warnings: Warning[]): string {
  const nearest = warnings.reduce((best, w, i) => (w.space < warnings[best].space ? i : best), 0);
  const { space, level } = warnings[nearest];
  if (level === 0) return "Nothing near the car";
  return `${Math.round(space * 100)} cm ${SIDES[nearest]}, level ${level}`;
}
