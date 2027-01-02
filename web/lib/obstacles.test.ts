import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { gunzipSync } from "node:zlib";
import { raysOf } from "./obstacles.ts";
import { aidBands, isLit, LEVEL_BLINKS, levelAt, warningsOf } from "./parking-aid.ts";
import { buildScene, comparable, entryName, initialState, reducer } from "./player.ts";
import { Replay } from "./replay.ts";
import { failed, type Meta, type ObstacleMeta } from "./types.ts";

// The files that the page really loads
const file = (name: string) => readFileSync(new URL(`../public/replay/${name}`, import.meta.url));
const meta = JSON.parse(file("meta.json").toString()) as Meta;
const obstacleMeta = JSON.parse(file("obstacles.json").toString()) as ObstacleMeta;
const replay = new Replay(meta, new Int8Array(gunzipSync(file("steps.bin"))), {
  meta: obstacleMeta,
  bytes: new Uint8Array(gunzipSync(file("obstacles.bin"))),
});

test("the drawn rays end where the obstacles are", () => {
  let hits = 0;
  for (const setup of obstacleMeta.setups) {
    for (const drive of setup.drives) {
      for (let step = 0; step < drive.path[1]; step += 7) {
        const rays = raysOf(replay, drive, (step + 0.01) * meta.period);
        assert.equal(rays.length, setup.zones.length);
        for (const { corners: [from, right, left], near } of rays) {
          if (near === 0) continue;
          hits++;
          // Somewhere on the arc between the corners is the surface of an obstacle
          const length = Math.hypot(right[0] - from[0], right[1] - from[1]);
          const start = Math.atan2(right[1] - from[1], right[0] - from[0]);
          const turn = Math.atan2(left[1] - from[1], left[0] - from[0]) - start;
          const width = Math.atan2(Math.sin(turn), Math.cos(turn));
          const missing = Math.min(
            ...[...Array(31).keys()].flatMap((k) => {
              const angle = start + (k / 30) * width;
              const [x, y] = [from[0] + length * Math.cos(angle), from[1] + length * Math.sin(angle)];
              return drive.obstacles.map((o) => Math.abs(Math.hypot(o[0] - x, o[1] - y) - o[2]));
            }),
          );
          assert.ok(missing < 0.015, `${missing} m away from every obstacle`);
        }
      }
    }
  }
  assert.ok(hits > 500, `only ${hits} rays hit something`);
});

test("the nearest distance of the parking aid is the real free space", () => {
  const { limits, body: [forward, halfLength, halfWidth] } = obstacleMeta.aid;
  const seen = new Set<number>();
  for (const { drives } of obstacleMeta.setups) {
    for (const drive of drives) {
      const path = replay.path(drive);
      for (let step = 0; step < drive.path[1]; step++) {
        const [cos, sin] = [Math.cos(path.heading[step]), Math.sin(path.heading[step])];
        const real = Math.min(
          ...drive.obstacles.map(([ox, oy, radius]) => {
            const [dx, dy] = [ox - path.x[step], oy - path.y[step]];
            const ahead = Math.max(Math.abs(dx * cos + dy * sin - forward) - halfLength, 0);
            const aside = Math.max(Math.abs(dy * cos - dx * sin) - halfWidth, 0);
            return Math.hypot(ahead, aside) - radius;
          }),
        );
        const warnings = warningsOf(replay, drive, (step + 0.01) * meta.period);
        assert.equal(warnings.length, 12);
        const space = Math.min(...warnings.map((w) => w.space));
        if (real < 1) assert.ok(space < real + 0.01 && space > real - 0.05, `${space} is not ${real}`);
        seen.add(levelAt(space, limits));
      }
    }
  }
  assert.deepEqual([...seen].sort(), [0, 1, 2, 3, 4, 5]);
});

test("reached levels stay lit and only the newest one blinks", () => {
  const clocks = [...Array(40).keys()].map((i) => i / 40);
  for (const clock of clocks) {
    assert.equal(isLit(2, 3, clock), true);
    assert.equal(isLit(4, 3, clock), false);
  }
  assert.equal(new Set(clocks.map((clock) => isLit(3, 3, clock))).size, 2);
  assert.ok(Math.max(...LEVEL_BLINKS) <= 3);
});

test("the bands are drawn at the distance of their level", () => {
  const { aid } = obstacleMeta;
  const [forward, halfLength, halfWidth] = aid.body;
  aidBands(aid).forEach((bands) =>
    bands.forEach((band, i) => {
      const spaces = band.map(([x, y]) =>
        Math.hypot(Math.max(Math.abs(x - forward) - halfLength, 0), Math.max(Math.abs(y) - halfWidth, 0)));
      assert.ok(Math.abs(Math.max(...spaces) - aid.limits[i]) < 1e-4);
      assert.ok(Math.min(...spaces) >= (aid.limits[i + 1] ?? 0));
    }),
  );
});

test("the setups are shown with their own drives and obstacles", () => {
  let state = reducer(initialState(replay), { type: "select", change: { source: "obstacles" } });
  assert.equal(state.selection.view, "one");
  assert.equal(entryName(replay, { source: "obstacles", way: 0 }, 0), "Ring of 12 sensors");
  assert.equal(buildScene(replay, state.selection).items[0].drive, obstacleMeta.setups[0].drives[0]);
  state = reducer(state, { type: "select", change: { view: "best" } });
  assert.equal(buildScene(replay, state.selection).items.length, 3);
  // Its obstacles stand in other places, so going around is only shown alone
  assert.ok(!comparable(replay, state.selection).includes(5));
  // Back to evolution, without anything left over
  state = reducer(state, { type: "select", change: { source: "evolution", view: "all" } });
  assert.equal(buildScene(replay, state.selection).items.length, 48);
});

test("only a hit or leaving the road counts as a failure", () => {
  const ends = obstacleMeta.setups.map((s) => s.drives.map(failed));
  assert.deepEqual(ends[0], Array(5).fill(false));
  assert.deepEqual(ends[2], Array(5).fill(true));
  assert.deepEqual(ends[5], Array(5).fill(false));
});
