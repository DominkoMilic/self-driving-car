import type { Scene, SceneItem } from "./player.ts";
import type { Replay } from "./replay.ts";
import { fillPieces, trackShape, type Point, type Square } from "./track.ts";

const FLOOR = "#505354";
const LINES = "#f2f2f2";
const OUTLINE = "#2c2e2f";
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
  const view = trackShape(replay.meta.tracks[scene.track], replay.meta.road).bounds;
  return [view.x + (across - 0.5) * view.size, view.y + (0.5 - down) * view.size];
}

function trackImage(replay: Replay, seed: number, width: number): HTMLCanvasElement {
  const key = `${seed}/${width}`;
  if (background?.key !== key) {
    const image = document.createElement("canvas");
    image.width = image.height = width;
    const g = image.getContext("2d")!;
    const { pieces, bounds } = trackShape(replay.meta.tracks[seed], replay.meta.road);
    g.fillStyle = FLOOR;
    g.fillRect(0, 0, width, width);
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
): void {
  const { bounds } = trackShape(replay.meta.tracks[scene.track], replay.meta.road);
  g.drawImage(trackImage(replay, scene.track, g.canvas.width), 0, 0);
  for (const item of scene.items) drawCar(g, replay, bounds, item, time, pixel);
  drawLabels(g, replay, bounds, scene.items, time, pixel);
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
  const crashed = pose.done && drive.end !== "finished";
  const place = (x: number, y: number) => toCanvas(view, g.canvas.width, x, y);
  const [x, y] = place(pose.x, pose.y);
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
