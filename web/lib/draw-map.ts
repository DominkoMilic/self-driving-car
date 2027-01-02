import { obstaclesOf, OBSTACLE_COLOUR, rayColour, raysOf, type Layers } from "./obstacles.ts";
import { aidBands, isLit, LEVEL_COLOURS, warningsOf } from "./parking-aid.ts";
import type { Scene, SceneItem } from "./player.ts";
import type { Replay } from "./replay.ts";
import { cornersOf } from "./lot.ts";
import { fillPieces, type Point, type Square } from "./track.ts";
import { failed, type LotBox } from "./types.ts";

const FLOOR = "#505354";
const LINES = "#f2f2f2";
const OUTLINE = "#2c2e2f";
/** A car in a parking lot that hit something. */
const CRASHED_COLOUR = "#e5262b";
export const WANTED_COLOUR = "#2f7d4f";
/** The same blue as in the simulator's camera. */
export const BLUE_LINE = "#1e5adc";
export const PARKED_COLOUR = "#9aa3ab";
/** Cars that are not highlighted leave a trail of this many steps: one second. */
const SHORT_TRAIL = 20;

type Background = { key: string; image: HTMLCanvasElement };
let background: Background | null = null;

const toCanvas = (view: Square, width: number, x: number, y: number): Point => [
  ((x - view.x) / view.size + 0.5) * width,
  (0.5 - (y - view.y) / view.size) * width,
];

/** Position on the floor of a point given as fractions of the map's width and height. */
export function toFloor(replay: Replay, scene: Scene, across: number, down: number): Point {
  const view = replay.shape(scene.track).bounds;
  return [view.x + (across - 0.5) * view.size, view.y + (0.5 - down) * view.size];
}

function trackImage(replay: Replay, track: number | string, width: number): HTMLCanvasElement {
  const key = `${track}/${width}`;
  if (background?.key !== key) {
    const image = document.createElement("canvas");
    image.width = image.height = width;
    const g = image.getContext("2d")!;
    const { pieces, bounds } = replay.shape(track);
    g.fillStyle = FLOOR;
    g.fillRect(0, 0, width, width);
    const lot = replay.lotOf(track);
    const fillBox = (box: LotBox, colour: string) => {
      g.fillStyle = colour;
      fillPieces(g, [cornersOf(box).map(([x, y]) => toCanvas(bounds, width, x, y))]);
    };
    if (lot) fillBox(lot.wanted, WANTED_COLOUR);
    for (const part of lot?.site?.line ?? []) fillBox(part, BLUE_LINE);
    for (const car of lot?.parked ?? []) fillBox(car, PARKED_COLOUR);
    g.fillStyle = LINES;
    fillPieces(g, pieces.map((p) => p.map(([x, y]) => toCanvas(bounds, width, x, y))));
    background = { key, image };
  }
  return background.image;
}

/** `pixel` is the number of canvas pixels in one pixel of the page. */
export function drawMap(
  g: CanvasRenderingContext2D,
  replay: Replay,
  scene: Scene,
  time: number,
  pixel: number,
  layers: Layers,
  clock: number,
): void {
  const { bounds } = replay.shape(scene.track);
  g.drawImage(trackImage(replay, scene.track, g.canvas.width), 0, 0);
  if (layers.rays) drawRays(g, replay, bounds, scene, time);
  if (layers.levels && scene.levels) drawLevels(g, replay, bounds, scene, time, clock);
  if (layers.obstacles) drawObstacles(g, replay, bounds, scene);
  for (const item of scene.items) drawCar(g, replay, bounds, item, time, pixel);
  drawLabels(g, replay, bounds, scene.items, time, pixel);
}

function drawRays(
  g: CanvasRenderingContext2D, replay: Replay, view: Square, scene: Scene, time: number,
): void {
  for (const { drive } of scene.items) {
    for (const { corners, near } of raysOf(replay, drive, time)) {
      const [red, green, blue, alpha] = rayColour(near);
      g.fillStyle = `rgb(${[red, green, blue].map((v) => Math.round(255 * v)).join(" ")} / ${alpha})`;
      fillPieces(g, [corners.map(([x, y]) => toCanvas(view, g.canvas.width, x, y))]);
    }
  }
}

function drawLevels(
  g: CanvasRenderingContext2D, replay: Replay, view: Square, scene: Scene, time: number, clock: number,
): void {
  for (const { drive } of scene.items) {
    const aid = replay.aidOf(drive);
    if (!aid) continue;
    const bands = aidBands(aid);
    const { x, y, heading } = replay.pose(drive, time);
    const [cos, sin] = [Math.cos(heading), Math.sin(heading)];
    const place = ([ahead, left]: Point) =>
      toCanvas(view, g.canvas.width, x + ahead * cos - left * sin, y + ahead * sin + left * cos);
    warningsOf(replay, drive, time).forEach(({ level }, sensor) => {
      bands[sensor].forEach((band, i) => {
        if (!isLit(i + 1, level, clock)) return;
        g.fillStyle = LEVEL_COLOURS[i];
        fillPieces(g, [band.map(place)]);
      });
    });
  }
}

function drawObstacles(
  g: CanvasRenderingContext2D, replay: Replay, view: Square, scene: Scene,
): void {
  g.fillStyle = OBSTACLE_COLOUR;
  for (const [x, y, radius] of obstaclesOf(replay, scene)) {
    g.beginPath();
    g.arc(...toCanvas(view, g.canvas.width, x, y), (radius / view.size) * g.canvas.width, 0, 2 * Math.PI);
    g.fill();
  }
}

function drawCar(
  g: CanvasRenderingContext2D,
  replay: Replay,
  view: Square,
  { drive, colour, strong, ghost }: SceneItem,
  time: number,
  pixel: number,
): void {
  const path = replay.path(drive);
  const pose = replay.pose(drive, time);
  const crashed = pose.done && failed(drive);
  const place = (x: number, y: number) => toCanvas(view, g.canvas.width, x, y);
  const [x, y] = place(pose.x, pose.y);
  const scale = g.canvas.width / view.size;
  const size = (strong ? 11 : 8) * pixel;
  g.save();
  g.strokeStyle = g.fillStyle = colour;
  g.globalAlpha = ghost ? 0.75 : crashed && !strong ? 0.45 : 1;
  if (!crashed || strong) {
    g.lineWidth = (strong ? 2.5 : 1.5) * pixel;
    g.beginPath();
    for (let i = strong ? 0 : Math.max(0, pose.step - SHORT_TRAIL); i <= pose.step; i++) {
      g.lineTo(...place(path.x[i], path.y[i]));
    }
    g.lineTo(x, y);
    g.stroke();
  }
  const body = replay.lotOf(drive.track) && replay.aidOf(drive)?.body;
  if (body) {
    // In a parking lot the size of the car matters, so its real outline is drawn
    const [cos, sin] = [Math.cos(pose.heading), Math.sin(pose.heading)];
    const middle: Point = [pose.x + body[0] * cos, pose.y + body[0] * sin];
    const outline = cornersOf([...middle, pose.heading, body[1], body[2]]).map((p) => place(...p));
    g.beginPath();
    outline.forEach((p) => g.lineTo(...p));
    g.closePath();
    g.lineWidth = (strong ? 2 : 1) * pixel;
    g.fillStyle = crashed ? CRASHED_COLOUR : colour;
    g.globalAlpha = strong ? 0.9 : 0.4;
    g.fill();
    g.strokeStyle = OUTLINE;
    g.stroke();
    if (!strong) return g.restore();
    // An arrow shows the front
    g.translate(...place(...middle));
    g.rotate(-pose.heading);
    g.beginPath();
    g.moveTo(0.35 * body[1] * scale, -0.45 * body[2] * scale);
    g.lineTo(0.75 * body[1] * scale, 0);
    g.lineTo(0.35 * body[1] * scale, 0.45 * body[2] * scale);
    g.stroke();
    return g.restore();
  }
  g.translate(x, y);
  g.beginPath();
  if (crashed) {
    const s = size * 0.55;
    g.moveTo(-s, -s);
    g.lineTo(s, s);
    g.moveTo(-s, s);
    g.lineTo(s, -s);
    g.lineWidth = 2.5 * pixel;
    g.stroke();
  } else {
    g.rotate(-pose.heading);
    g.moveTo(size, 0);
    g.lineTo(-size * 0.7, size * 0.65);
    g.lineTo(-size * 0.7, -size * 0.65);
    g.closePath();
    g.lineWidth = 2 * pixel;
    if (!ghost) {
      g.strokeStyle = OUTLINE;
      g.stroke();
      g.fill();
    } else g.stroke();
  }
  g.restore();
}

/** Names go on top of all cars. Where they would overlap, the last drawn car keeps its name. */
function drawLabels(
  g: CanvasRenderingContext2D,
  replay: Replay,
  view: Square,
  items: SceneItem[],
  time: number,
  pixel: number,
): void {
  const placed: Point[] = [];
  g.font = `600 ${14 * pixel}px Barlow, Arial, sans-serif`;
  g.lineWidth = 4 * pixel;
  g.strokeStyle = OUTLINE;
  g.fillStyle = "#ffffff";
  for (const { drive, label } of items.toReversed()) {
    if (!label) continue;
    const pose = replay.pose(drive, time);
    const [x, y] = toCanvas(view, g.canvas.width, pose.x, pose.y);
    if (placed.some(([a, b]) => Math.abs(a - x) < 90 * pixel && Math.abs(b - y) < 18 * pixel)) continue;
    placed.push([x, y]);
    const right = g.canvas.width - g.measureText(label).width - 6 * pixel;
    const left = Math.min(x + 12 * pixel, right);
    g.strokeText(label, left, y - 8 * pixel);
    g.fillText(label, left, y - 8 * pixel);
  }
}
