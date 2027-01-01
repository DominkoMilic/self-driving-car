import * as THREE from "three";
import { OBSTACLE_COLOUR, rayColour, type Ray } from "./obstacles.ts";
import type { Point } from "./track.ts";

/** Height of the sensors above the floor. */
const RAY_HEIGHT_M = 0.035;

/** The cylinders of sim/obstacles.py. */
export function buildObstacles(places: Point[], radius: number, height: number): THREE.Group {
  const group = new THREE.Group();
  for (const [x, y] of places) {
    const can = new THREE.Mesh(
      new THREE.CylinderGeometry(radius, radius, height, 40).rotateX(Math.PI / 2),
      new THREE.MeshStandardMaterial({ color: OBSTACLE_COLOUR, roughness: 0.55 }),
    );
    can.position.set(x, y, height / 2);
    can.castShadow = true;
    can.receiveShadow = true;
    group.add(can);
  }
  return group;
}

/** The slices that the sensors measure, as flat see-through triangles around the cars. */
export class RayFan extends THREE.Mesh<THREE.BufferGeometry, THREE.MeshBasicMaterial> {
  constructor(rays: number) {
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.BufferAttribute(new Float32Array(rays * 9), 3));
    geometry.setAttribute("color", new THREE.BufferAttribute(new Float32Array(rays * 12), 4));
    super(
      geometry,
      new THREE.MeshBasicMaterial({
        vertexColors: true, transparent: true, depthWrite: false, side: THREE.DoubleSide, toneMapped: false,
      }),
    );
    this.frustumCulled = false;
  }

  update(rays: Ray[]): void {
    const { position, color } = this.geometry.attributes;
    rays.forEach(({ corners, near }, ray) => {
      corners.forEach(([x, y], k) => {
        position.setXYZ(3 * ray + k, x, y, RAY_HEIGHT_M);
        color.setXYZW(3 * ray + k, ...rayColour(near));
      });
    });
    this.geometry.setDrawRange(0, 3 * rays.length);
    position.needsUpdate = color.needsUpdate = true;
  }
}
