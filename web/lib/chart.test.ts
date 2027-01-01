import assert from "node:assert/strict";
import { test } from "node:test";
import { nearestAt, ticksOf } from "./chart.ts";

test("the axis has round steps and reaches the highest value", () => {
  assert.deepEqual(ticksOf(0, 100), [0, 20, 40, 60, 80, 100]);
  assert.deepEqual(ticksOf(0, 0.2744), [0, 0.1, 0.2, 0.3]);
  for (const [low, high] of [[-13, 88], [0, 1], [0, 447], [0, 0.0153]]) {
    const ticks = ticksOf(low, high);
    assert.ok(ticks.at(-1)! >= high && ticks.includes(0));
    assert.ok(ticks.length >= 3 && ticks.length <= 7);
  }
});

test("the nearest number is found", () => {
  assert.equal(nearestAt([0, 10, 20], 14), 1);
  assert.equal(nearestAt([0, 10, 20], 99), 2);
});
