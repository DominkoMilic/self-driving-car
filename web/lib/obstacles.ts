// Obstacles and sensor readings, prepared for the top view and the 3D view alike.
import type { Scene } from "./player.ts";
import type { Replay } from "./replay.ts";
import type { Point } from "./track.ts";
import type { Cylinder, Drive, ObstacleDrive } from "./types.ts";

/** What can be switched off for a cleaner picture. */
export type Layers = { obstacles: boolean; rays: boolean; levels: boolean };

/** The same orange as in the simulator's camera. */
export const OBSTACLE_COLOUR = "#c85a28";

/** One zone of a sensor: a triangle from the sensor to where its slice ends. */
export type Ray = {
  corners: [Point, Point, Point];
  /** 0 when nothing is in range, up to 1 when something is very close. */
  near: number;
};

export function obstaclesOf(replay: Replay, scene: Scene): Cylinder[] {
  for (const { drive } of scene.items) {
    if (replay.setupOf(drive)) return (drive as ObstacleDrive).obstacles;
  }
  return replay.lotOf(scene.track)?.site?.obstacles ?? [];
}

/** What the sensors of a car measured at a time. Empty for drives without sensors. */
export function raysOf(replay: Replay, drive: Drive, time: number): Ray[] {
  const setup = replay.setupOf(drive);
  if (!setup || !replay.obstacles) return [];
  const { step } = replay.pose(drive, time);
  const path = replay.path(drive);
  // The readings belong to a recorded step, so they are drawn from the place of that step
  const [x, y, heading] = [path.x[step], path.y[step], path.heading[step]];
  const [cos, sin] = [Math.cos(heading), Math.sin(heading)];
  const { maxRange } = replay.obstacles.meta;
  const readings = replay.readings(drive as ObstacleDrive, step);
  return setup.zones.map(([forward, left, angle], i) => {
    const from: Point = [x + forward * cos - left * sin, y + forward * sin + left * cos];
    const end = (side: number): Point => {
      const direction = heading + angle + (side * setup.slice) / 2;
      return [
        from[0] + readings[i] * Math.cos(direction),
        from[1] + readings[i] * Math.sin(direction),
      ];
    };
    return { corners: [from, end(-1), end(1)], near: Math.max(0, 1 - readings[i] / maxRange) };
  });
}

/** Blue and faint where nothing is seen, then from yellow to red. Values from 0 to 1. */
export function rayColour(near: number): [number, number, number, number] {
  if (near === 0) return [0.35, 0.7, 1, 0.06];
  return [1, 0.85 * (1 - near) ** 1.5, 0.1, 0.3 + 0.25 * near];
}
