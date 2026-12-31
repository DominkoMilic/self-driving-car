// What is shown and how playback moves on. Pure functions, used as a React reducer.
import type { Replay } from "./replay.ts";
import type { Car, Drive, Entry } from "./types.ts";

export type Source = "evolution" | "training";
export type View = "all" | "one" | "best";

export type Selection = {
  source: Source;
  view: View;
  gen: number;
  car: number;
  track: number;
  /** Also show the automatic driver. */
  ghost: boolean;
  /** Generations shown in the "best" view. */
  shown: number[];
};

export type PlayerState = {
  replay: Replay;
  selection: Selection;
  time: number;
  playing: boolean;
  speed: number;
  /** Go to the next generation when all cars are done. */
  auto: boolean;
  /** Seconds waited at the end before going to the next generation. */
  waited: number;
};

export type Action =
  | { type: "select"; change: Partial<Selection>; keepTime?: boolean }
  | { type: "go"; gen: number }
  | { type: "open"; gen: number }
  | { type: "toggle"; gen: number }
  | { type: "tick"; seconds: number }
  | { type: "seek"; time: number }
  | { type: "play"; playing: boolean }
  | { type: "restart" }
  | { type: "speed"; speed: number }
  | { type: "auto"; auto: boolean };

export type SceneItem = {
  drive: Drive;
  colour: string;
  /** Drawn larger and with its whole path. */
  strong: boolean;
  label: string;
  ghost: boolean;
  /** Number of the car, where a click can open it. */
  car?: number;
};

export type Scene = { track: number; items: SceneItem[]; duration: number };

export const BEST_COLOUR = "#ffcf1f";
export const CAR_COLOUR = "#c4d3dc";
const ONE_COLOUR = "#ff9a5c";
const GHOST_COLOUR = "#ffffff";
/** Early to late. The colours get lighter, so the order shows without telling hues apart. */
const RAMP = [
  [126, 87, 194],
  [190, 75, 170],
  [232, 92, 110],
  [250, 140, 70],
  [255, 225, 70],
];
const MAX_NAMED = 12;
const WAIT_S = 0.8;

export const entriesOf = (replay: Replay, source: Source): Entry[] => replay.meta.showcase[source];

/** The cars of one generation. A training round has one: the network itself. */
export function carsOf(replay: Replay, source: Source, gen: number): Car[] {
  if (source === "evolution") return replay.meta.generations[gen].cars;
  return [{ ...replay.meta.showcase.training[gen], parents: [] }];
}

export const bestIndex = (cars: Entry[]): number =>
  cars.reduce((best, car, i) => (car.score > cars[best].score ? i : best), 0);

export function colourOf(gen: number, count: number): string {
  const at = (gen / Math.max(count - 1, 1)) * (RAMP.length - 1);
  const i = Math.min(Math.floor(at), RAMP.length - 2);
  const mixed = RAMP[i].map((c, k) => Math.round(c + (RAMP[i + 1][k] - c) * (at - i)));
  return `rgb(${mixed.join(",")})`;
}

/** Every 10th generation or every 5th training round, and the last one. */
export function someGenerations(replay: Replay, source: Source): number[] {
  const count = entriesOf(replay, source).length;
  const every = source === "evolution" ? 10 : 5;
  return [...Array(count).keys()].filter((g) => g % every === 0 || g === count - 1);
}

/** The automatic driver's drives, one for every track that can be chosen. */
export function expertDrives(replay: Replay, { source, view, gen }: Selection): Drive[] {
  if (view === "best" || source === "training") return replay.meta.showcase.expert.drives;
  return replay.meta.generations[gen].expert;
}

export function buildScene(replay: Replay, selection: Selection): Scene {
  const { source, view, gen, track } = selection;
  const expert = expertDrives(replay, selection)[track];
  const items: SceneItem[] = [];
  if (selection.ghost) {
    const label = "automatic driver";
    items.push({ drive: expert, colour: GHOST_COLOUR, strong: false, label, ghost: true });
  }
  if (view === "best") {
    const entries = entriesOf(replay, source);
    const named = selection.shown.length <= MAX_NAMED;
    for (const g of selection.shown) {
      items.push({
        drive: entries[g].drives[track],
        colour: colourOf(g, entries.length),
        strong: named,
        label: named ? String(g) : "",
        ghost: false,
      });
    }
  } else {
    const cars = carsOf(replay, source, gen);
    const best = bestIndex(cars);
    const one = view === "one";
    // The best car last, so that it is drawn on top
    const order = one ? [selection.car] : [...cars.keys()].filter((i) => i !== best).concat(best);
    for (const i of order) {
      items.push({
        drive: cars[i].drives[track],
        colour: i === best ? BEST_COLOUR : one ? ONE_COLOUR : CAR_COLOUR,
        strong: one || i === best,
        label: !one && i === best ? `best: car ${i}` : "",
        ghost: false,
        car: i,
      });
    }
  }
  const duration = Math.max(1, ...items.map((item) => replay.duration(item.drive)));
  return { track: expert.track, items, duration };
}

export function initialState(replay: Replay): PlayerState {
  return {
    replay,
    selection: {
      source: "evolution",
      view: "all",
      gen: 0,
      car: 0,
      track: 0,
      ghost: false,
      shown: someGenerations(replay, "evolution"),
    },
    time: 0,
    playing: false,
    speed: 1,
    auto: false,
    waited: 0,
  };
}

function select(state: PlayerState, change: Partial<Selection>, keepTime = false): PlayerState {
  const { replay, selection: old } = state;
  const next = { ...old, ...change };
  if (next.source !== old.source) {
    next.gen = 0;
    next.car = 0;
    next.shown = someGenerations(replay, next.source);
    if (next.source === "training" && next.view === "all") next.view = "best";
  }
  const cars = carsOf(replay, next.source, next.gen);
  if (next.view === "one" && old.view !== "one" && change.car === undefined) {
    next.car = bestIndex(cars);
  }
  next.car = Math.min(next.car, cars.length - 1);
  // The shared tracks are more than the tracks of one generation
  next.track = Math.min(next.track, expertDrives(replay, next).length - 1);
  const moved = (["source", "view", "gen", "car", "track"] as const).some((k) => next[k] !== old[k]);
  const time = moved && !keepTime ? 0 : Math.min(state.time, buildScene(replay, next).duration);
  return { ...state, selection: next, time, waited: 0 };
}

export function reducer(state: PlayerState, action: Action): PlayerState {
  const { replay, selection } = state;
  const count = entriesOf(replay, selection.source).length;
  switch (action.type) {
    case "select":
      return select(state, action.change, action.keepTime);
    case "go": {
      const { gen } = action;
      if (gen < 0 || gen >= count) return state;
      return select(state, { gen, car: bestIndex(carsOf(replay, selection.source, gen)) });
    }
    case "open": {
      const view = selection.source === "evolution" ? "all" : "one";
      const shown = selection.view === "best" ? select(state, { view }) : state;
      return reducer(shown, { type: "go", gen: action.gen });
    }
    case "toggle": {
      const shown = selection.shown.includes(action.gen)
        ? selection.shown.filter((g) => g !== action.gen)
        : [...selection.shown, action.gen].sort((a, b) => a - b);
      return select(state, { shown });
    }
    case "tick": {
      if (!state.playing) return state;
      const { duration } = buildScene(replay, selection);
      if (state.time < duration) {
        const time = Math.min(state.time + action.seconds * state.speed, duration);
        return { ...state, time, waited: 0 };
      }
      if (!state.auto || selection.view === "best" || selection.gen === count - 1) {
        return { ...state, playing: false };
      }
      const waited = state.waited + action.seconds;
      if (waited < WAIT_S) return { ...state, waited };
      return reducer(state, { type: "go", gen: selection.gen + 1 });
    }
    case "seek":
      return { ...state, time: action.time, waited: 0 };
    case "play": {
      const ended = state.time >= buildScene(replay, selection).duration;
      return { ...state, playing: action.playing, time: action.playing && ended ? 0 : state.time };
    }
    case "restart":
      return { ...state, time: 0, playing: true, waited: 0 };
    case "speed":
      return { ...state, speed: action.speed };
    case "auto":
      return { ...state, auto: action.auto };
  }
}
