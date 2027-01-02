// The shape of public/replay/meta.json, written by tools/build_replay.py.
// Lengths are in metres, angles in radians and scores in percent.

/** First step, number of steps, start x (mm), start y (mm), start heading (headingStep). */
export type PathPosition = [number, number, number, number, number];

export type Drive = {
  /** Seed of the track, or the name of a parking lot. */
  track: number | string;
  /** 1 is anticlockwise, -1 is clockwise. */
  direction: 1 | -1;
  end: string;
  score: number;
  distance: number;
  /** Mean distance from the centre line. */
  center: number;
  path: PathPosition;
  /** First free space of the parking aid, if it was recorded. Every step has one per sensor. */
  aid?: number;
};

/** An obstacle: x, y, radius and height. */
export type Cylinder = [number, number, number, number];

/** A drive with obstacles, and what the distance sensors measured. */
export type ObstacleDrive = Drive & {
  /** Free space around the car at the end, or the smallest one of a drive around obstacles. */
  gap: number;
  /** In most setups the first one stands on the road and the others beside it. */
  obstacles: Cylinder[];
  /** First reading of this drive. Every step has one reading per zone. */
  scan: number;
  aid: number;
};

/** Sensors used in the obstacle drives. A zone is forward, left and direction, seen from the car. */
export type Setup = {
  id: "ring" | "front" | "none" | "slow" | "back" | "around";
  zones: [number, number, number][];
  /** Angle that each zone covers. */
  slice: number;
  drives: ObstacleDrive[];
};

/** public/replay/obstacles.json, written by tools/build_obstacles.py. */
export type ObstacleMeta = {
  run: string;
  headingStep: number;
  steeringSteps: number;
  readingStep: number;
  maxRange: number;
  /** Size of the packed paths. The sensor readings follow them. */
  pathBytes: number;
  /** Size of the sensor readings. The free spaces of the parking aid follow them. */
  scanBytes: number;
  aid: Aid;
  setups: Setup[];
};

/** The parking aid. */
export type Aid = {
  /** Direction of every sensor, 0 = ahead, positive = left. */
  angles: number[];
  /** Free space in metres where levels 1 to 5 begin. */
  limits: number[];
  /** The body: its middle ahead of the rear axle, half its length and half its width. */
  body: [number, number, number];
};

/** Middle x and y, direction, half the length and half the width. */
export type LotBox = [number, number, number, number, number];

export type LotData = {
  kind: string;
  spaces: LotBox[];
  parked: LotBox[];
  wanted: LotBox;
  /** Where the rear axle must end, and the direction. */
  goal: [number, number, number];
  /** How the finished car chose to park here. */
  way?: Way;
  /** Where the lot belongs to a complete drive. Everything is in the world of the track then. */
  site?: SiteData;
};

/** What leads to a parking lot. */
export type SiteData = {
  track: TrackData;
  /** The blue line and the bar at its end. */
  line: LotBox[];
  /** The one on the road comes first. */
  obstacles: Cylinder[];
};

export type Way = "forwards" | "backwards" | "sideways";

/** public/replay/parking-<way>.json, written by tools/build_parking.py. */
export type ParkingMeta = {
  /** "any": the finished car, which chooses the way for every lot. */
  way: Way | "any";
  run: string;
  readingStep: number;
  /** Size of the packed paths. The free spaces of the parking aid follow them. */
  pathBytes: number;
  aid: Aid;
  lots: Record<string, LotData>;
  /** Cars in a generation. Only some of them are shown. */
  population: number;
  /** The generations that are shown. */
  numbers: number[];
  stats: { best: number; mean: number; parked: number; runs: number }[];
  generations: { cars: Car[]; expert: Drive[] }[];
  showcase: Entry[];
  /** The test in lots that were used once: lots parked by the first and by the finished car. */
  test: { lots: number; first: number; chosen: number } | null;
  period: number;
  headingStep: number;
  steeringSteps: number;
  /** The markings of the road, where the lots belong to complete drives. */
  road?: Road;
};

/** Ways to end a drive without a crash or leaving the road. */
const GOOD_ENDS = ["finished", "stopped", "needless stop", "parked", "not parked", "left the lot"];
export const failed = (drive: Drive): boolean => !GOOD_ENDS.includes(drive.end);

/** One car, with one drive on every track of its group. */
export type Entry = { score: number; drives: Drive[] };
export type Car = Entry & {
  parents: number[];
  /** Its number in the generation, where not all cars are shown. */
  number?: number;
};

export type TrackData = { length: number; points: number[] };

export type GenerationStats = {
  best: number;
  mean: number;
  expert: number;
  finished_runs: number;
  runs: number;
};

export type Road = { width: number; edge: number; center: number; dash: number; gap: number };

export type CameraSettings = {
  height: number;
  forward: number;
  pitch: number;
  focal: number;
  width: number;
  rows: number;
  /** First row and end row of the part that the network sees. */
  crop: [number, number];
};

export type Meta = {
  runs: string[];
  period: number;
  headingStep: number;
  steeringSteps: number;
  road: Road;
  camera: CameraSettings;
  tracks: Record<string, TrackData>;
  stats: GenerationStats[];
  generations: { cars: Car[]; expert: Drive[] }[];
  showcase: {
    expert: Entry;
    evolution: Entry[];
    training: Entry[];
    trainingError: number[];
  };
};
