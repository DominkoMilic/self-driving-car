// What is shown and how playback moves on. Pure functions, used as a React reducer.
import type { Replay } from "./replay.ts";
import type { Car, Drive, Entry, ParkingMeta, Setup } from "./types.ts";

export type Source = "evolution" | "training" | "obstacles" | "parking";
export type View = "all" | "one" | "best";

export type Selection = {
  source: Source;
  view: View;
  gen: number;
  car: number;
  track: number;
  /** Which way of parking, as an index of Replay.parking. */
  way: number;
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

export type Scene = {
  track: number | string;
  items: SceneItem[];
  duration: number;
  /** The distance levels can be drawn. With many cars in one place they would cover each other. */
  levels: boolean;
};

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
/** With so few generations, all are shown at first. */
const FEW = 10;

/** What is shown of the recorded drives. */
export type Shown = Pick<Selection, "source" | "way">;

export const parkingOf = (replay: Replay, { way }: Shown): ParkingMeta => replay.parking[way].meta;

/** Learned over generations of many cars. */
export const evolves = (source: Source): boolean => source === "evolution" || source === "parking";

/** Generations, training rounds, or sensor setups. */
export function entriesOf(replay: Replay, shown: Shown): Entry[] {
  const { source } = shown;
  if (source === "parking") return parkingOf(replay, shown).showcase;
  return source === "obstacles" ? setupEntries(replay) : replay.meta.showcase[source];
}

/** The score of a drive with obstacles is the part of the lap that was driven. */
const setupEntries = (replay: Replay): Entry[] =>
  (replay.obstacles?.meta.setups ?? []).map(({ drives }) => ({
    score: drives.reduce((sum, d) => sum + d.score, 0) / drives.length,
    drives,
  }));

const SETUP_NAMES: Record<Setup["id"], string> = {
  ring: "Ring of 12 sensors",
  front: "One front sensor",
  none: "No safety layer",
  slow: "Slow approach",
  back: "Driving backwards",
  around: "Going around",
};

/** The number of a generation. Of the parking cars, not every generation is shown. */
export const numberOf = (replay: Replay, shown: Shown, gen: number): number =>
  shown.source === "parking" ? parkingOf(replay, shown).numbers[gen] : gen;

/** The number of a car in its generation. */
export const carNumber = (cars: Car[], index: number): number => cars[index].number ?? index;

export function entryName(replay: Replay, shown: Shown, gen: number): string {
  const { source } = shown;
  if (source === "obstacles") return SETUP_NAMES[replay.obstacles!.meta.setups[gen].id];
  return `${evolves(source) ? "Generation" : "Round"} ${numberOf(replay, shown, gen)}`;
}

/** The cars of one generation. A training round and a sensor setup have one. */
export function carsOf(replay: Replay, shown: Shown, gen: number): Car[] {
  if (shown.source === "evolution") return replay.meta.generations[gen].cars;
  if (shown.source === "parking") return parkingOf(replay, shown).generations[gen].cars;
  return [{ ...entriesOf(replay, shown)[gen], parents: [] }];
}

export const bestIndex = (cars: Entry[]): number =>
  cars.reduce((best, car, i) => (car.score > cars[best].score ? i : best), 0);

export function colourOf(gen: number, count: number): string {
  const at = (gen / Math.max(count - 1, 1)) * (RAMP.length - 1);
  const i = Math.min(Math.floor(at), RAMP.length - 2);
  const mixed = RAMP[i].map((c, k) => Math.round(c + (RAMP[i + 1][k] - c) * (at - i)));
  return `rgb(${mixed.join(",")})`;
}

/** The entries that can be shown together. Setups need the same obstacles for that. */
export const comparable = (replay: Replay, shown: Shown): number[] =>
  [...entriesOf(replay, shown).keys()].filter(
    (i) => shown.source !== "obstacles" || replay.obstacles!.meta.setups[i].id !== "around",
  );

/** Every 10th generation or every 5th training round, and the last one, or three sensor setups. */
export function someGenerations(replay: Replay, shown: Shown): number[] {
  const { source } = shown;
  const count = entriesOf(replay, shown).length;
  // The slow approach and driving backwards take another way, so they are not compared with the others at first
  if (source === "obstacles") return [0, 1, 2];
  if (source === "parking" && count <= FEW) return [...Array(count).keys()];
  const every = { evolution: 10, training: 5, parking: 10 }[source];
  return [...Array(count).keys()].filter((g) => g % every === 0 || g === count - 1);
}

/** The automatic driver's drives, one for every track that can be chosen. */
export function expertDrives(replay: Replay, { source, view, gen }: Selection): Drive[] {
  if (view === "best" || source !== "evolution") return replay.meta.showcase.expert.drives;
  return replay.meta.generations[gen].expert;
}

/** One drive for every track or parking lot that can be chosen. */
export function choicesOf(replay: Replay, selection: Selection): Drive[] {
  if (selection.source !== "parking") return expertDrives(replay, selection);
  const { view, gen } = selection;
  const entries = view === "best" ? entriesOf(replay, selection) : carsOf(replay, selection, gen);
  return entries[0].drives;
}

export function buildScene(replay: Replay, selection: Selection): Scene {
  const { source, view, gen, track } = selection;
  const choice = choicesOf(replay, selection)[track];
  const items: SceneItem[] = [];
  if (selection.ghost && source !== "parking") {
    const label = "automatic driver";
    items.push({ drive: choice, colour: GHOST_COLOUR, strong: false, label, ghost: true });
  }
  if (view === "best") {
    const entries = entriesOf(replay, selection);
    const named = selection.shown.length <= MAX_NAMED;
    for (const g of selection.shown) {
      items.push({
        drive: entries[g].drives[track],
        colour: colourOf(g, entries.length),
        strong: named,
        label: named ? (source === "obstacles" ? entryName(replay, selection, g) : String(numberOf(replay, selection, g))) : "",
        ghost: false,
      });
    }
  } else {
    const cars = carsOf(replay, selection, gen);
    const best = bestIndex(cars);
    const one = view === "one";
    // The best car last, so that it is drawn on top
    const order = one ? [selection.car] : [...cars.keys()].filter((i) => i !== best).concat(best);
    for (const i of order) {
      items.push({
        drive: cars[i].drives[track],
        colour: i === best ? BEST_COLOUR : one ? ONE_COLOUR : CAR_COLOUR,
        strong: one || i === best,
        label: !one && i === best ? `best: car ${carNumber(cars, i)}` : "",
        ghost: false,
        car: i,
      });
    }
  }
  const duration = Math.max(1, ...items.map((item) => replay.duration(item.drive)));
  return { track: choice.track, items, duration, levels: source === "obstacles" || items.length === 1 };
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
      way: 0,
      ghost: false,
      shown: someGenerations(replay, { source: "evolution", way: 0 }),
    },
    time: 0,
    playing: false,
    speed: 1,
    auto: false,
    waited: 0,
  };
}

/** For a replay that has only one evolution of parking. */
export const parkingState = (replay: Replay): PlayerState =>
  select(initialState(replay), { source: "parking" });

function select(state: PlayerState, change: Partial<Selection>, keepTime = false): PlayerState {
  const { replay, selection: old } = state;
  const next = { ...old, ...change };
  if (next.source !== old.source || next.way !== old.way) {
    next.gen = 0;
    next.car = 0;
    next.shown = someGenerations(replay, next);
    if (next.source === "training" && next.view === "all") next.view = "best";
    if (next.source === "obstacles") next.view = "one";
  }
  const cars = carsOf(replay, next, next.gen);
  if (next.view === "one" && old.view !== "one" && change.car === undefined) {
    next.car = bestIndex(cars);
  }
  next.car = Math.min(next.car, cars.length - 1);
  // The shared tracks are more than the tracks of one generation
  next.track = Math.min(next.track, choicesOf(replay, next).length - 1);
  const moved = (["source", "way", "view", "gen", "car", "track"] as const).some((k) => next[k] !== old[k]);
  const time = moved && !keepTime ? 0 : Math.min(state.time, buildScene(replay, next).duration);
  return { ...state, selection: next, time, waited: 0 };
}

export function reducer(state: PlayerState, action: Action): PlayerState {
  const { replay, selection } = state;
  const count = entriesOf(replay, selection).length;
  switch (action.type) {
    case "select":
      return select(state, action.change, action.keepTime);
    case "go": {
      const { gen } = action;
      if (gen < 0 || gen >= count) return state;
      return select(state, { gen, car: bestIndex(carsOf(replay, selection, gen)) });
    }
    case "open": {
      const view = evolves(selection.source) ? "all" : "one";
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
