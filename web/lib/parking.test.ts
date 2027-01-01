import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { gunzipSync } from "node:zlib";
import { warningsOf } from "./parking-aid.ts";
import { bestIndex, buildScene, initialState, numberOf, parkingOf, reducer } from "./player.ts";
import { Replay, WAYS } from "./replay.ts";
import type { LotBox, Meta, ParkingMeta } from "./types.ts";

// The files that the page really loads
const file = (name: string) => readFileSync(new URL(`../public/replay/${name}`, import.meta.url));
const replay = new Replay(
  JSON.parse(file("meta.json").toString()) as Meta,
  new Int8Array(gunzipSync(file("steps.bin"))),
  null,
  WAYS.map((way) => ({
    meta: JSON.parse(file(`parking-${way}.json`).toString()) as ParkingMeta,
    bytes: new Uint8Array(gunzipSync(file(`parking-${way}.bin`))),
  })),
);
const start = reducer(initialState(replay), { type: "select", change: { source: "parking" } });

/** Farthest that a corner of the car is outside a box, in metres. Negative when all are inside. */
function outside([x, y, heading, halfLength, halfWidth]: LotBox, corners: [number, number][]): number {
  return Math.max(...corners.map(([px, py]) => {
    const [dx, dy] = [px - x, py - y];
    const along = Math.abs(dx * Math.cos(heading) + dy * Math.sin(heading)) - halfLength;
    const across = Math.abs(dy * Math.cos(heading) - dx * Math.sin(heading)) - halfWidth;
    return Math.max(along, across);
  }));
}

test("cars that count as parked stand inside the green space", () => {
  let parked = 0;
  for (const { meta } of replay.parking) {
    const [middle, halfLength, halfWidth] = meta.aid.body;
    for (const { drives } of [...meta.showcase, ...meta.generations.flatMap((g) => g.cars)]) {
      for (const drive of drives) {
        if (drive.end !== "parked") continue;
        parked++;
        const { x, y, heading } = replay.pose(drive, Infinity);
        const corners = [[1, 1], [1, -1], [-1, 1], [-1, -1]].map(([a, b]): [number, number] => {
          const [ahead, left] = [middle + a * halfLength, b * halfWidth];
          return [
            x + ahead * Math.cos(heading) - left * Math.sin(heading),
            y + ahead * Math.sin(heading) + left * Math.cos(heading),
          ];
        });
        const out = outside(meta.lots[drive.track].wanted, corners);
        assert.ok(out < 0.002, `${out} m outside`);
      }
    }
  }
  assert.ok(parked > 100, `only ${parked} cars parked`);
});

test("every shown generation has its cars, its best one and its lots", () => {
  replay.parking.forEach(({ meta }, way) => {
    assert.equal(meta.generations.length, meta.numbers.length);
    assert.equal(meta.stats.length, meta.numbers.length);
    assert.equal(meta.showcase.length, meta.numbers.length);
    const state = reducer(start, { type: "select", change: { way } });
    assert.equal(parkingOf(replay, state.selection).way, WAYS[way]);
    const last = reducer(state, { type: "go", gen: meta.numbers.length - 1 });
    assert.equal(numberOf(replay, last.selection, last.selection.gen), meta.numbers.at(-1));
    const scene = buildScene(replay, last.selection);
    assert.equal(scene.items.length, meta.generations.at(-1)!.cars.length);
    assert.equal(scene.items.at(-1)!.car, bestIndex(meta.generations.at(-1)!.cars));
    assert.ok(replay.lotOf(scene.track));
  });
});

test("the distance levels are shown for one parking car, not for many at once", () => {
  assert.equal(buildScene(replay, start.selection).levels, false);
  const one = reducer(start, { type: "select", change: { view: "one" } });
  const scene = buildScene(replay, one.selection);
  assert.equal(scene.levels, true);
  assert.equal(warningsOf(replay, scene.items[0].drive, 0).length, 12);
});

test("a lot that only the best view has is not kept in other views, and tracks still work", () => {
  const best = reducer(start, { type: "select", change: { view: "best", track: 4 } });
  assert.equal(best.selection.track, 4);
  const all = reducer(best, { type: "select", change: { view: "all" } });
  assert.ok(all.selection.track < 4);
  const evolution = reducer(all, { type: "select", change: { source: "evolution" } });
  assert.equal(replay.lotOf(buildScene(replay, evolution.selection).track), undefined);
});
