import * as THREE from "three";
import { buildCar, MAX_STEER_RAD, WHEEL_RADIUS_M, WHEELBASE_M, type CarParts } from "./car-model.ts";
import type { Pose } from "./replay.ts";

const WHEEL_SIDE_M = 0.069;
const HIDDEN = new THREE.Matrix4().makeScale(0, 0, 0);

let shared: CarParts | undefined;

/** Many cars, drawn with four draw calls however many there are. */
export class CarSet extends THREE.Group {
  private readonly bodies: THREE.InstancedMesh[];
  private readonly paint: THREE.InstancedMesh;
  private readonly wheels: THREE.InstancedMesh;

  constructor(count: number, opacity = 1) {
    super();
    const parts = (shared ??= buildCar());
    const look = { transparent: opacity < 1, opacity };
    const make = (geometry: THREE.BufferGeometry, material: THREE.Material, each = 1) => {
      const mesh = new THREE.InstancedMesh(geometry, material, count * each);
      mesh.castShadow = opacity === 1;
      mesh.frustumCulled = false; // the cars move, and three.js would use their first places
      this.add(mesh);
      return mesh;
    };
    const dark = new THREE.MeshStandardMaterial({ ...look, vertexColors: true, metalness: 0.3, roughness: 0.3 });
    this.paint = make(
      parts.paint,
      new THREE.MeshStandardMaterial({ ...look, metalness: 0.15, roughness: 0.3 }),
    );
    const lights = new THREE.MeshBasicMaterial({ ...look, vertexColors: true });
    this.bodies = [this.paint, make(parts.dark, dark), make(parts.lights, lights)];
    this.wheels = make(parts.wheel, dark, 2);
  }

  place(index: number, pose: Pose): void {
    const car = new THREE.Matrix4().makeRotationZ(pose.heading).setPosition(pose.x, pose.y, 0);
    for (const mesh of this.bodies) mesh.setMatrixAt(index, car);
    const turned = new THREE.Matrix4().makeRotationZ(pose.steering * MAX_STEER_RAD);
    [1, -1].forEach((side, i) => {
      turned.setPosition(WHEELBASE_M, side * WHEEL_SIDE_M, WHEEL_RADIUS_M);
      this.wheels.setMatrixAt(2 * index + i, car.clone().multiply(turned));
    });
    this.changed();
  }

  hide(index: number): void {
    for (const mesh of this.bodies) mesh.setMatrixAt(index, HIDDEN);
    for (const i of [0, 1]) this.wheels.setMatrixAt(2 * index + i, HIDDEN);
    this.changed();
  }

  colour(index: number, colour: THREE.Color): void {
    this.paint.setColorAt(index, colour);
    this.paint.instanceColor!.needsUpdate = true;
  }

  private changed(): void {
    for (const mesh of [...this.bodies, this.wheels]) mesh.instanceMatrix.needsUpdate = true;
  }

  /** The shapes are shared by all sets and stay. */
  dispose(): void {
    for (const mesh of [...this.bodies, this.wheels]) {
      mesh.dispose();
      (mesh.material as THREE.Material).dispose();
    }
  }
}
