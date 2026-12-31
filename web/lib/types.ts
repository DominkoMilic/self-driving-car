// The shape of public/replay/meta.json, written by tools/build_replay.py.
// Lengths are in metres, angles in radians and scores in percent.

/** First step, number of steps, start x (mm), start y (mm), start heading (headingStep). */
export type PathPosition = [number, number, number, number, number];

export type Drive = {
  track: number;
  /** 1 is anticlockwise, -1 is clockwise. */
  direction: 1 | -1;
  end: string;
  score: number;
  distance: number;
  /** Mean distance from the centre line. */
  center: number;
  path: PathPosition;
};

/** One car, with one drive on every track of its group. */
export type Entry = { score: number; drives: Drive[] };
export type Car = Entry & { parents: number[] };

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
