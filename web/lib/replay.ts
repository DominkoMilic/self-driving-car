import type { Drive, Meta } from "./types.ts";

export type Path = {
  count: number;
  x: Float32Array;
  y: Float32Array;
  heading: Float32Array;
  steering: Float32Array;
};

export type Pose = {
  x: number;
  y: number;
  heading: number;
  steering: number;
  step: number;
  done: boolean;
};

/** The recorded drives. Nothing is simulated here, only read back. */
export class Replay {
  readonly meta: Meta;
  private readonly steps: Int8Array;
  private readonly paths = new Map<number, Path>();

  constructor(meta: Meta, steps: Int8Array) {
    this.meta = meta;
    this.steps = steps;
  }

  /** Unpacks one path. See class Steps in tools/build_replay.py for the format. */
  path(drive: Drive): Path {
    const [first, count, x0, y0, heading0] = drive.path;
    const known = this.paths.get(first);
    if (known) return known;
    const { steps, meta } = this;
    const column = steps.length / 4;
    const path: Path = {
      count,
      x: new Float32Array(count),
      y: new Float32Array(count),
      heading: new Float32Array(count),
      steering: new Float32Array(count),
    };
    let [x, y, heading] = [x0, y0, heading0];
    let [dx, dy, turn] = [0, 0, 0];
    for (let i = 0; i < count; i++) {
      const at = first + i;
      x += dx += steps[at];
      y += dy += steps[column + at];
      heading += turn += steps[2 * column + at];
      path.x[i] = x / 1000;
      path.y[i] = y / 1000;
      path.heading[i] = heading * meta.headingStep;
      path.steering[i] = steps[3 * column + at] / meta.steeringSteps;
    }
    this.paths.set(first, path);
    return path;
  }

  /** Where a car is at a time in seconds, between the recorded steps. */
  pose(drive: Drive, time: number): Pose {
    const p = this.path(drive);
    const at = Math.min(time / this.meta.period, p.count - 1);
    const i = Math.floor(at);
    const j = Math.min(i + 1, p.count - 1);
    const mix = (values: Float32Array) => values[i] + (values[j] - values[i]) * (at - i);
    return {
      x: mix(p.x),
      y: mix(p.y),
      heading: mix(p.heading),
      steering: p.steering[i],
      step: i,
      done: at >= p.count - 1,
    };
  }

  duration(drive: Drive): number {
    return (drive.path[1] - 1) * this.meta.period;
  }
}

async function get(url: string): Promise<Response> {
  const response = await fetch(url);
  if (!response.ok || !response.body) throw new Error(`Could not load ${url} (${response.status})`);
  return response;
}

export async function loadReplay(base = "/replay"): Promise<Replay> {
  if (typeof DecompressionStream === "undefined") {
    throw new Error("This browser is too old to open the recorded drives.");
  }
  const [meta, packed] = await Promise.all([get(`${base}/meta.json`), get(`${base}/steps.bin`)]);
  const steps = new Response(packed.body!.pipeThrough(new DecompressionStream("gzip")));
  return new Replay(await meta.json(), new Int8Array(await steps.arrayBuffer()));
}
