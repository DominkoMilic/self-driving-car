import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { gunzipSync } from "node:zlib";
import { raysOf } from "./obstacles.ts";
import { buildScene, entryName, initialState, reducer } from "./player.ts";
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

/** Distance from a place to the nearest obstacle's surface along a direction, or the limit. */
function measure(from: number[], angle: number, places: number[][], limit: number): number {
  const { radius } = obstacleMeta.obstacle;
  let nearest = limit;
  for (const [x, y] of places) {
    const [dx, dy] = [x - from[0], y - from[1]];
    const along = dx * Math.cos(angle) + dy * Math.sin(angle);
    const aside = Math.abs(dy * Math.cos(angle) - dx * Math.sin(angle));
    if (along > 0 && aside < radius) nearest = Math.min(nearest, along - Math.sqrt(radius ** 2 - aside ** 2));
  }
  return nearest;
}

test("the drawn rays end where the obstacles are", () => {
  let hits = 0;
  for (const setup of obstacleMeta.setups) {
    for (const drive of setup.drives) {
      for (let step = 0; step < drive.path[1]; step += 7) {
        const rays = raysOf(replay, drive, (step + 0.01) * meta.period);
        assert.equal(rays.length, setup.zones.length);
        rays.forEach(({ corners: [from, right, left], near }) => {
          const shown = Math.hypot(right[0] - from[0], right[1] - from[1]);
          const start = Math.atan2(right[1] - from[1], right[0] - from[0]);
          const turn = Math.atan2(left[1] - from[1], left[0] - from[0]) - start;
          const width = Math.atan2(Math.sin(turn), Math.cos(turn));
          // The simulator uses 5 rays per zone
          const real = Math.min(
            ...[0, 1, 2, 3, 4].map((k) =>
              measure(from, start + (k / 4) * width, drive.obstacles, obstacleMeta.maxRange)),
          );
          if (shown < 0.02) return; // too short to have a direction
          // At the rim of a cylinder a rounded position can decide between a hit and a miss
          const close = [-0.004, 0, 0.004].some((shift) => {
            const turned = [0, 1, 2, 3, 4].map((k) =>
              measure(from, start + (k / 4) * width + shift, drive.obstacles, obstacleMeta.maxRange));
            return Math.abs(Math.min(...turned) - shown) < 0.04;
          });
          assert.ok(Math.abs(real - shown) < 0.04 || close, `${shown} is not ${real}`);
          if (near > 0) hits++;
        });
      }
    }
  }
  assert.ok(hits > 500, `only ${hits} rays hit something`);
});

test("the setups are shown with their own drives and obstacles", () => {
  let state = reducer(initialState(replay), { type: "select", change: { source: "obstacles" } });
  assert.equal(state.selection.view, "one");
  assert.equal(entryName(replay, "obstacles", 0), "Ring of 12 sensors");
  assert.equal(buildScene(replay, state.selection).items[0].drive, obstacleMeta.setups[0].drives[0]);
  state = reducer(state, { type: "select", change: { view: "best" } });
  assert.equal(buildScene(replay, state.selection).items.length, 3);
  // Back to evolution, without anything left over
  state = reducer(state, { type: "select", change: { source: "evolution", view: "all" } });
  assert.equal(buildScene(replay, state.selection).items.length, 48);
});

test("only a hit or leaving the road counts as a failure", () => {
  const ends = obstacleMeta.setups.map((s) => s.drives.map(failed));
  assert.deepEqual(ends[0], Array(5).fill(false));
  assert.deepEqual(ends[2], Array(5).fill(true));
});
