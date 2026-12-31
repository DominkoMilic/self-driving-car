import type { Replay } from "./replay.ts";
import { fillPieces, trackShape, type Point } from "./track.ts";
import type { Drive } from "./types.ts";

const FRAME = "#ffcf1f";
const NEAR_M = 0.02;

/** Redraws the camera view from the recorded position, with the camera model of sim/camera.py. */
export function drawCamera(
  g: CanvasRenderingContext2D,
  replay: Replay,
  drive: Drive,
  time: number,
): void {
  const { width, height } = g.canvas;
  const c = replay.meta.camera;
  const pose = replay.pose(drive, time);
  const scale = width / c.width;
  const [cos, sin] = [Math.cos(pose.heading), Math.sin(pose.heading)];
  const [cosPitch, sinPitch] = [Math.cos(c.pitch), Math.sin(c.pitch)];

  /** Right, down and depth, seen from the camera. */
  const toCamera = ([x, y]: Point) => {
    const [dx, dy] = [x - pose.x, y - pose.y];
    const ahead = dx * cos + dy * sin - c.forward;
    const left = dy * cos - dx * sin;
    return [-left, c.height * cosPitch - ahead * sinPitch, ahead * cosPitch + c.height * sinPitch];
  };
  const toPixel = ([right, down, depth]: number[]): Point => [
    (c.width / 2 + (c.focal * right) / depth) * scale,
    (c.rows / 2 + (c.focal * down) / depth) * scale,
  ];

  const horizon = (c.rows / 2 - c.focal * Math.tan(c.pitch)) * scale;
  g.fillStyle = "#96a5b4";
  g.fillRect(0, 0, width, horizon);
  g.fillStyle = "#5f5f5f";
  g.fillRect(0, horizon, width, height - horizon);

  const visible: Point[][] = [];
  for (const piece of trackShape(replay.meta.tracks[drive.track], replay.meta.road).pieces) {
    const corners = piece.map(toCamera);
    if (corners.every((p) => p[2] <= NEAR_M)) continue;
    const clipped: number[][] = [];
    corners.forEach((a, i) => {
      // Cut off what is behind the camera
      const b = corners[(i + 1) % corners.length];
      if (a[2] > NEAR_M) clipped.push(a);
      if (a[2] > NEAR_M !== b[2] > NEAR_M) {
        const f = (NEAR_M - a[2]) / (b[2] - a[2]);
        clipped.push(a.map((v, k) => v + (b[k] - v) * f));
      }
    });
    visible.push(clipped.map(toPixel));
  }
  g.fillStyle = "#f0f0f0";
  fillPieces(g, visible);

  // The part that the network sees
  g.strokeStyle = FRAME;
  g.lineWidth = 2;
  g.strokeRect(1, c.crop[0] * scale, width - 2, (c.crop[1] - c.crop[0]) * scale);

  // Steering: the bar grows to the left for a left turn
  const [middle, y] = [width / 2, height - 34];
  g.strokeStyle = "#d8d8d8";
  g.strokeRect(middle - 160, y, 320, 16);
  g.fillStyle = FRAME;
  g.fillRect(middle, y, -pose.steering * 160, 16);
}
