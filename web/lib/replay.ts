import type { Drive, Meta, ObstacleDrive, ObstacleMeta, Setup } from "./types.ts";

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

/** The drives with obstacles, which are saved in files of their own. */
export type ObstacleRuns = { meta: ObstacleMeta; bytes: Uint8Array };

/** The recorded drives. Nothing is simulated here, only read back. */
export class Replay {
  readonly meta: Meta;
  private readonly steps: Int8Array;
  readonly obstacles: ObstacleRuns | null;
  private readonly obstacleSteps: Int8Array;
  private readonly setups = new Map<Drive, Setup>();
  private readonly paths = new Map<Drive, Path>();

  constructor(meta: Meta, steps: Int8Array, obstacles: ObstacleRuns | null = null) {
    this.meta = meta;
    this.steps = steps;
    this.obstacles = obstacles;
    this.obstacleSteps = new Int8Array(
      obstacles?.bytes.slice(0, obstacles.meta.pathBytes).buffer ?? new ArrayBuffer(0),
    );
    for (const setup of obstacles?.meta.setups ?? []) {
      for (const drive of setup.drives) this.setups.set(drive, setup);
    }
  }

  /** The sensors of a drive with obstacles. */
  setupOf(drive: Drive): Setup | undefined {
    return this.setups.get(drive);
  }

  /** Distances in metres that the sensors measured at a step, one for every zone. */
  readings(drive: ObstacleDrive, step: number): number[] {
    const count = this.setups.get(drive)?.zones.length ?? 0;
    return this.distances((this.obstacles?.meta.pathBytes ?? 0) + drive.scan + step * count, count);
  }

  /** Free space in metres from the body of the car, one for every sensor of the parking aid. */
  spaces(drive: ObstacleDrive, step: number): number[] {
    if (!this.obstacles) return [];
    const { pathBytes, scanBytes, aid } = this.obstacles.meta;
    const count = aid.angles.length;
    return this.distances(pathBytes + scanBytes + drive.aid + step * count, count);
  }

  private distances(first: number, count: number): number[] {
    if (!this.obstacles) return [];
    const { meta, bytes } = this.obstacles;
    return [...bytes.subarray(first, first + count)].map((v) => v * meta.readingStep);
  }

  /** Unpacks one path. See class Steps in tools/build_replay.py for the format. */
  path(drive: Drive): Path {
    const [first, count, x0, y0, heading0] = drive.path;
    const known = this.paths.get(drive);
    if (known) return known;
    const { meta } = this;
    const steps = this.setups.has(drive) ? this.obstacleSteps : this.steps;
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
    this.paths.set(drive, path);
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
  const unpack = async (name: string) => {
    const packed = (await get(`${base}/${name}.bin`)).body!;
    return new Response(packed.pipeThrough(new DecompressionStream("gzip"))).arrayBuffer();
  };
  const read = async (name: string) => (await get(`${base}/${name}.json`)).json();
  const [meta, steps, obstacleMeta, obstacleBytes] = await Promise.all([
    read("meta"), unpack("steps"), read("obstacles"), unpack("obstacles"),
  ]);
  const obstacles = { meta: obstacleMeta, bytes: new Uint8Array(obstacleBytes) };
  return new Replay(meta, new Int8Array(steps), obstacles);
}
