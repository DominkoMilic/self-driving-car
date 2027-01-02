import { lotShape } from "./lot.ts";
import { trackShape, type TrackShape } from "./track.ts";
import type {
  Aid, CameraSettings, Drive, LotData, Meta, ObstacleDrive, ObstacleMeta, ParkingMeta, Setup, Way,
} from "./types.ts";

/** Ways of parking with recorded drives in public/replay/. */
export const WAYS: Way[] = ["forwards", "backwards", "sideways"];

/** Where the camera of the car is, as in configs/camera.yaml. Checked by a test. */
export const CAMERA: CameraSettings = {
  height: 0.12, forward: 0.17, pitch: 0.3490658503988659, focal: 134.25594098836478, width: 320, rows: 240, crop: [75, 182],
};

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

/** Drives in files of their own: first the packed paths, then the readings of the sensors. */
export type ObstacleRuns = { meta: ObstacleMeta; bytes: Uint8Array };
export type ParkingRuns = { meta: ParkingMeta; bytes: Uint8Array };
/** Where the drives of such a file are found. */
type File = { bytes: Uint8Array; steps: Int8Array; aid: Aid; aidStart: number; readingStep: number };

/** The recorded drives. Nothing is simulated here, only read back. */
export class Replay {
  readonly meta: Meta;
  private readonly steps: Int8Array;
  readonly obstacles: ObstacleRuns | null;
  /** One for every way of parking that has evolved. */
  readonly parking: ParkingRuns[];
  private readonly setups = new Map<Drive, Setup>();
  private readonly files = new Map<Drive, File>();
  private readonly paths = new Map<Drive, Path>();

  constructor(
    meta: Meta, steps: Int8Array, obstacles: ObstacleRuns | null = null, parking: ParkingRuns[] = [],
  ) {
    this.meta = meta;
    this.steps = steps;
    this.obstacles = obstacles;
    this.parking = parking;
    const fileOf = ({ meta: own, bytes }: ObstacleRuns | ParkingRuns, aidStart: number): File => ({
      bytes, aidStart, aid: own.aid, readingStep: own.readingStep,
      steps: new Int8Array(bytes.slice(0, own.pathBytes).buffer),
    });
    if (obstacles) {
      const file = fileOf(obstacles, obstacles.meta.pathBytes + obstacles.meta.scanBytes);
      for (const setup of obstacles.meta.setups) {
        for (const drive of setup.drives) {
          this.setups.set(drive, setup);
          this.files.set(drive, file);
        }
      }
    }
    for (const runs of parking) {
      const file = fileOf(runs, runs.meta.pathBytes);
      const cars = [...runs.meta.generations.flatMap((g) => g.cars), ...runs.meta.showcase];
      for (const { drives } of cars) for (const drive of drives) this.files.set(drive, file);
    }
  }

  /** The sensors of a drive with obstacles. */
  setupOf(drive: Drive): Setup | undefined {
    return this.setups.get(drive);
  }

  /** The parking aid of a drive that has one. */
  aidOf(drive: Drive): Aid | undefined {
    return drive.aid === undefined ? undefined : this.files.get(drive)?.aid;
  }

  /** The parking lot of a drive or a scene. Tracks are not parking lots. */
  lotOf(track: number | string): LotData | undefined {
    return this.parking.find(({ meta }) => track in meta.lots)?.meta.lots[track];
  }

  /** The white markings of a track or a parking lot, and the floor around them. */
  shape(track: number | string): TrackShape {
    const lot = this.lotOf(track);
    return lot ? lotShape(lot, this.meta.road) : trackShape(this.meta.tracks[track], this.meta.road);
  }

  /** Distances in metres that the sensors measured at a step, one for every zone. */
  readings(drive: ObstacleDrive, step: number): number[] {
    const count = this.setups.get(drive)?.zones.length ?? 0;
    return this.distances(drive, (this.obstacles?.meta.pathBytes ?? 0) + drive.scan + step * count, count);
  }

  /** Free space in metres from the body of the car, one for every sensor of the parking aid. */
  spaces(drive: Drive, step: number): number[] {
    const file = this.files.get(drive);
    if (!file || drive.aid === undefined) return [];
    const count = file.aid.angles.length;
    return this.distances(drive, file.aidStart + drive.aid + step * count, count);
  }

  private distances(drive: Drive, first: number, count: number): number[] {
    const file = this.files.get(drive);
    if (!file) return [];
    return [...file.bytes.subarray(first, first + count)].map((v) => v * file.readingStep);
  }

  /** Unpacks one path. See class Steps in tools/build_replay.py for the format. */
  path(drive: Drive): Path {
    const [first, count, x0, y0, heading0] = drive.path;
    const known = this.paths.get(drive);
    if (known) return known;
    const { meta } = this;
    const steps = this.files.get(drive)?.steps ?? this.steps;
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

async function unpack(url: string): Promise<ArrayBuffer> {
  if (typeof DecompressionStream === "undefined") {
    throw new Error("This browser is too old to open the recorded drives.");
  }
  const packed = (await get(`${url}.bin`)).body!;
  return new Response(packed.pipeThrough(new DecompressionStream("gzip"))).arrayBuffer();
}

const read = async (url: string) => (await get(`${url}.json`)).json();

async function runs(url: string) {
  const [meta, bytes] = await Promise.all([read(url), unpack(url)]);
  return { meta, bytes: new Uint8Array(bytes) };
}

export async function loadReplay(base = "/replay"): Promise<Replay> {
  const [meta, steps, obstacles, parking] = await Promise.all([
    read(`${base}/meta`), unpack(`${base}/steps`), runs(`${base}/obstacles`),
    Promise.all(WAYS.map((way) => runs(`${base}/parking-${way}`))),
  ]);
  return new Replay(meta, new Int8Array(steps), obstacles, parking);
}

/** One evolution of parking on its own, without any tracks. */
export function parkingReplay(parking: ParkingRuns): Replay {
  const { period, headingStep, steeringSteps, run, road } = parking.meta;
  const nobody = { score: 0, drives: [] };
  return new Replay(
    {
      runs: [run], period, headingStep, steeringSteps,
      road: road ?? { width: 0, edge: 0, center: 0, dash: 0, gap: 0 },
      camera: CAMERA,
      tracks: {}, stats: [], generations: [],
      showcase: { expert: nobody, evolution: [], training: [], trainingError: [] },
    },
    new Int8Array(),
    null,
    [parking],
  );
}

export const loadRun = async (id: string): Promise<Replay> => parkingReplay(await runs(`/history/${id}`));
