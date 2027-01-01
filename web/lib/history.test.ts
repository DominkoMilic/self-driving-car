import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { test } from "node:test";
import { gunzipSync } from "node:zlib";
import { chosenRuns, compare, mainTest, MOST_COMPARED, resultText, type History } from "./history.ts";
import { buildScene, parkingState, reducer } from "./player.ts";
import { CAMERA, parkingReplay } from "./replay.ts";
import type { ParkingMeta } from "./types.ts";

/** In m/s: the fastest command, and a real car can drive 15% faster than told. */
const TOP_SPEED = 0.4 * 1.15;

const history: History = JSON.parse(readFileSync("content/history.json", "utf8"));
const run = (id: string) => history.runs.find((r) => r.id === id)!;

test("every run is complete and has a place in the timeline", () => {
  const placed = history.steps.flatMap((step) => step.runs ?? []);
  assert.deepEqual(placed.toSorted(), history.runs.map((r) => r.id).toSorted());
  for (const r of history.runs) {
    assert.ok(r.title && r.goal && r.result, r.id);
    assert.ok(r.from === null || run(r.from), r.id);
    for (const { lines } of r.charts) for (const { values } of lines) assert.equal(values.length, r.numbers.length, r.id);
    for (const t of r.tests) assert.ok(t.good <= t.total, r.id);
  }
});

test("only what was counted in the same way is compared", () => {
  const before = run("guard-sideways");
  const after = run("tune-sideways");
  const both = compare([before, after]);
  assert.ok(both.otherScores, "fine-tuning counts points in another way");
  assert.deepEqual(both.charts.map((c) => c.id), ["share"]);
  for (const { id, results } of both.tests) {
    results.forEach((t, i) => assert.equal(t, [before, after][i].tests.find((own) => own.id === id)));
  }
  assert.deepEqual(compare([run("park-backwards"), run("park-sideways")]).charts.map((c) => c.id), ["share", "score"]);
  assert.deepEqual(compare([run("m6"), run("park-forwards")]).charts, []);
});

test("unknown and double runs in the address are ignored", () => {
  assert.deepEqual(chosenRuns(history.runs, ["m6", "nothing", "m6", "evolution"]).map((r) => r.id), ["m6", "evolution"]);
  assert.equal(chosenRuns(history.runs, history.runs.map((r) => r.id)).length, MOST_COMPARED);
});

test("large tests are shown in percent and small ones as a count", () => {
  const result = { id: "", title: "", word: "", facts: [] };
  assert.equal(resultText({ ...result, good: 983, total: 1000 }), "98.3%");
  assert.equal(resultText({ ...result, good: 19, total: 20 }), "19 of 20");
  assert.equal(mainTest(run("m8-small"))?.total, 100);
});

test("the recorded generations of a run can be played", () => {
  const recorded = history.runs.filter((r) => r.replay);
  assert.ok(recorded.length > 0);
  for (const { id } of recorded) {
    assert.ok(existsSync(`public/history/${id}.bin`), id);
    const meta: ParkingMeta = JSON.parse(readFileSync(`public/history/${id}.json`, "utf8"));
    const replay = parkingReplay({ meta, bytes: new Uint8Array(gunzipSync(readFileSync(`public/history/${id}.bin`))) });
    for (const drive of meta.generations.flatMap((g) => g.cars).flatMap((car) => car.drives)) {
      const { x, y } = replay.pose(drive, replay.duration(drive));
      const [goalX, goalY] = replay.lotOf(drive.track)!.goal;
      const off = Math.abs(Math.hypot(x - goalX, y - goalY) - drive.distance);
      // A parked car stands still. Any other can still drive one step after its last recorded place
      const step = drive.end === "parked" ? 0 : TOP_SPEED * meta.period;
      assert.ok(off < 0.002 + step, `${id} ${drive.end}: ${off}`);
    }
    let state = parkingState(replay);
    assert.equal(state.selection.source, "parking");
    state = reducer(state, { type: "go", gen: meta.numbers.length - 1 });
    const scene = buildScene(replay, state.selection);
    assert.ok(scene.items.length > 1 && scene.duration > 1, id);
  }
});

test("the camera is the one of the recorded car", () => {
  assert.deepEqual(CAMERA, JSON.parse(readFileSync("public/replay/meta.json", "utf8")).camera);
});
