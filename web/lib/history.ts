// The shape of content/history.json, written by tools/build_history.py, and what the pages make of it.
import type { Way } from "./types.ts";

export type Chart = {
  id: "share" | "score" | "error" | "copied" | "difference";
  title: string;
  unit: string;
  /** One value for every one of the `numbers` of the run. */
  lines: { name: string; values: number[] }[];
};

export type RunTest = {
  /** The same for tests that were the same, so only these can be compared. */
  id: string;
  title: string;
  good: number;
  total: number;
  /** What the good ones did, for example "parked". */
  word: string;
  facts: [string, string | number][];
};

export type Run = {
  id: string;
  /** Folder in runs/. */
  run: string;
  title: string;
  goal: string;
  result: string;
  status: "finished" | "stopped" | "running";
  /** The run whose cars it started with. */
  from: string | null;
  /** Its drives are also on the page "Watch the cars". */
  page: string | null;
  step: string;
  kind: "evolution" | "training";
  way: Way | null;
  unit: "Generation" | "Round";
  /** The generations or rounds in the charts. */
  numbers: number[];
  charts: Chart[];
  settings: [string, string | number][];
  hours: number;
  /** The same for runs that count their score or error in the same way. */
  measure: string;
  date: string;
  commit: string;
  tests: RunTest[];
  /** Some generations can be watched, from public/history/<id>.json. */
  replay: boolean;
};

export type Step = { id: string; title: string; log: string; tried: string; found: string; runs?: string[] };
export type History = { steps: Step[]; runs: Run[]; falseStarts: { run: string; reason: string }[] };

export const MOST_COMPARED = 3;

export const settingOf = (run: Run, name: string): string | number | undefined =>
  run.settings.find(([key]) => key === name)?.[1];

/** The test that says most about a run: the one with the most drives, and of equal ones the last, which is the hardest. */
export function mainTest(run: Run): RunTest | undefined {
  return run.tests.reduce<RunTest | undefined>((best, test) => (best && best.total > test.total ? best : test), undefined);
}

/** "98.3%" for large tests, and "19 of 20" for small ones, where percent would look too exact. */
export const resultText = ({ good, total }: RunTest): string =>
  total >= 1000 ? `${((100 * good) / total).toFixed(1)}%` : `${good} of ${total}`;

export const isRun = (run: Run | undefined): run is Run => run !== undefined;

/** Runs with the given ids, without unknown ones and doubles, and no more than can be compared. */
export function chosenRuns(runs: Run[], ids: string[]): Run[] {
  return [...new Set(ids)].map((id) => runs.find((run) => run.id === id)).filter(isRun).slice(0, MOST_COMPARED);
}

export type Comparison = {
  /** Charts that all runs have, with one line for every run. */
  charts: { id: Chart["id"]; title: string; unit: string; line: string; values: number[][] }[];
  /** Every test of any run. `undefined`: this run did not take it. */
  tests: { id: string; title: string; results: (RunTest | undefined)[] }[];
  /** The scores were not counted in the same way, so their chart is left out. */
  otherScores: boolean;
};

export function compare(runs: Run[]): Comparison {
  const charts: Comparison["charts"] = [];
  const otherScores = new Set(runs.map((run) => run.measure)).size > 1;
  for (const { id, title, unit, lines } of runs[0]?.charts ?? []) {
    const same = runs.map((run) => run.charts.find((chart) => chart.id === id && chart.title === title));
    if (same.some((chart) => !chart) || (otherScores && id !== "share")) continue;
    charts.push({ id, title, unit, line: lines[0].name, values: same.map((chart) => chart!.lines[0].values) });
  }
  const tests = new Map<string, string>();
  for (const run of runs) for (const test of run.tests) tests.set(test.id, test.title);
  return {
    charts,
    otherScores,
    tests: [...tests].map(([id, title]) => ({
      id, title, results: runs.map((run) => run.tests.find((test) => test.id === id)),
    })),
  };
}

/** A table with a row for every number that any of the runs has. */
export function mergedRows(numbers: number[][], values: number[][], digits: number): string[][] {
  const all = [...new Set(numbers.flat())].sort((a, b) => a - b);
  return all.map((n) => [
    String(n),
    ...values.map((own, i) => own[numbers[i].indexOf(n)]?.toFixed(digits) ?? ""),
  ]);
}

/** Sums over all evolutions and trainings. */
export function totals({ runs }: History) {
  const sum = (name: string) => runs.reduce((all, run) => all + Number(settingOf(run, name) ?? 0), 0);
  return { runs: runs.length, drives: sum("Drives in total"), hours: runs.reduce((all, run) => all + run.hours, 0) };
}
