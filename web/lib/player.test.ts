import assert from "node:assert/strict";
import { test } from "node:test";
import { buildScene, initialState, reducer, type PlayerState } from "./player.ts";
import { Replay } from "./replay.ts";
import type { Drive, Entry, Meta } from "./types.ts";

const STEPS = 21; // one second

const drive = (track: number, score = 50): Drive => ({
  track, direction: 1, end: "finished", score, distance: 1, center: 0, path: [0, STEPS, 1000, 0, 0],
});
const entry = (tracks: number, score = 50): Entry => ({
  score, drives: Array.from({ length: tracks }, (_, i) => drive(i, score)),
});

/** 12 generations of 3 cars on 3 tracks, 6 training rounds, and 5 shared tracks. */
function start(): PlayerState {
  const generation = {
    cars: [10, 30, 20].map((score) => ({ ...entry(3, score), parents: [] })),
    expert: entry(3).drives,
  };
  const meta = {
    period: 0.05, headingStep: 0.002, steeringSteps: 127,
    generations: Array(12).fill(generation),
    showcase: {
      expert: entry(5), evolution: Array(12).fill(entry(5)), training: Array(6).fill(entry(5)), trainingError: [],
    },
  } as unknown as Meta;
  return initialState(new Replay(meta, new Int8Array(4 * STEPS)));
}
const select = (state: PlayerState, change: Partial<PlayerState["selection"]>) =>
  reducer(state, { type: "select", change });

test("paths are unpacked from changes of the change", () => {
  // x moves by 2, 5, 9 mm; y stands still; heading turns by 1, 1, 1; steering is given directly
  const steps = Int8Array.from([0, 2, 3, 4, 0, 0, 0, 0, 0, 1, 0, 0, 127, -127, 0, 0]);
  const replay = new Replay({ period: 0.05, headingStep: 0.002, steeringSteps: 127 } as Meta, steps);
  const path = replay.path({ ...drive(0), path: [0, 4, 100, -50, 10] });
  assert.deepEqual([...path.x].map((v) => Math.round(v * 1000)), [100, 102, 107, 116]);
  assert.deepEqual([...path.y].map((v) => Math.round(v * 1000)), [-50, -50, -50, -50]);
  assert.deepEqual([...path.heading].map((v) => Math.round(v / 0.002)), [10, 11, 12, 13]);
  assert.deepEqual([...path.steering], [1, -1, 0, 0]);
});

test("a track that only the shared view has is not kept in other views", () => {
  const shared = select(select(start(), { view: "best" }), { track: 4 });
  assert.equal(shared.selection.track, 4);
  const all = select(shared, { view: "all" });
  assert.equal(all.selection.track, 2);
  assert.equal(buildScene(all.replay, all.selection).items.length, 3);
});

test("the best car is drawn last and is chosen when one car is shown", () => {
  const state = start();
  assert.equal(buildScene(state.replay, state.selection).items.at(-1)?.car, 1);
  assert.equal(select(state, { view: "one" }).selection.car, 1);
});

test("training has no view with all cars", () => {
  const state = select(start(), { source: "training" });
  assert.equal(state.selection.view, "best");
  assert.deepEqual(state.selection.shown, [0, 5]);
  assert.equal(reducer(state, { type: "open", gen: 3 }).selection.view, "one");
});

test("playback stops at the end, or goes to the next generation", () => {
  const run = (state: PlayerState, ticks: number) => {
    for (let i = 0; i < ticks; i++) state = reducer(state, { type: "tick", seconds: 0.1 });
    return state;
  };
  const playing = reducer(start(), { type: "play", playing: true });
  const ended = run(playing, 15);
  assert.equal(ended.playing, false);
  assert.equal(ended.time, 1);
  assert.equal(reducer(ended, { type: "play", playing: true }).time, 0);
  const next = run(reducer(playing, { type: "auto", auto: true }), 21);
  assert.equal(next.playing, true);
  assert.equal(next.selection.gen, 1);
});

test("generations outside the run are refused", () => {
  const state = start();
  assert.equal(reducer(state, { type: "go", gen: -1 }), state);
  assert.equal(reducer(state, { type: "go", gen: 12 }), state);
});
