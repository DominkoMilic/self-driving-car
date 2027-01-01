import assert from "node:assert/strict";
import { test } from "node:test";
import * as THREE from "three";
import { buildCar, MAX_STEER_RAD, WHEELBASE_M } from "./car-model.ts";
import { CarSet } from "./car-set.ts";
import { buildTrail } from "./ground.ts";

const near = (actual: number, expected: number, within = 1e-6) =>
  assert.ok(Math.abs(actual - expected) <= within, `${actual} is not ${expected}`);

const pose = { x: 1.2, y: -0.7, heading: 2, steering: 0.5, step: 0, done: false };

test("the 3D car has the size that the simulator assumes", () => {
  const { paint, dark } = buildCar();
  const size = new THREE.Box3();
  for (const part of [paint, dark]) {
    part.computeBoundingBox();
    size.union(part.boundingBox!);
  }
  near(size.max.x, 0.22, 0.005); // front and rear from the rear axle, sim/obstacles.py
  near(size.min.x, -0.05, 0.005);
  near(size.max.y, 0.08, 0.002);
  near(size.min.y, -0.08, 0.002);
  near(size.min.z, 0, 0.001); // the wheels stand on the floor
});

test("cars stand at the recorded place and point where they drive", () => {
  const cars = new CarSet(2);
  cars.place(1, pose);
  const body = cars.children[0] as THREE.InstancedMesh;
  const matrix = new THREE.Matrix4();
  body.getMatrixAt(1, matrix);
  const origin = new THREE.Vector3().applyMatrix4(matrix);
  near(origin.x, pose.x);
  near(origin.y, pose.y);
  const ahead = new THREE.Vector3(1, 0, 0).applyMatrix4(matrix).sub(origin);
  near(Math.atan2(ahead.y, ahead.x), pose.heading);
});

test("front wheels turn to the left for positive steering", () => {
  const cars = new CarSet(1);
  cars.place(0, { ...pose, x: 0, y: 0, heading: 0 });
  const wheels = cars.children[3] as THREE.InstancedMesh;
  const matrix = new THREE.Matrix4();
  for (const [i, side] of [[0, 1], [1, -1]]) {
    wheels.getMatrixAt(i, matrix);
    const middle = new THREE.Vector3().applyMatrix4(matrix);
    near(middle.x, WHEELBASE_M);
    assert.equal(Math.sign(middle.y), side);
    const ahead = new THREE.Vector3(1, 0, 0).applyMatrix4(matrix).sub(middle);
    near(Math.atan2(ahead.y, ahead.x), 0.5 * MAX_STEER_RAD);
  }
});

test("a trail has six corners per step and follows the path", () => {
  const path = {
    count: 3,
    x: Float32Array.from([0, 1, 2]), y: Float32Array.from([0, 0, 0]),
    heading: new Float32Array(3), steering: new Float32Array(3),
  };
  const places = buildTrail(path, 0.02, "#fff", 1).geometry.getAttribute("position");
  assert.equal(places.count, 12);
  near(places.getX(6), 1); // the second step starts where the first one ends
  near(Math.abs(places.getY(0)), 0.01);
});
