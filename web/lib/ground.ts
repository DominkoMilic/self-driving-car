import * as THREE from "three";
import type { Path } from "./replay.ts";
import type { Point, TrackShape } from "./track.ts";

const MARGIN_M = 0.5;
const THICKNESS_M = 0.1;
const LINE_HEIGHT_M = 0.002;
const SPACE_HEIGHT_M = 0.0015;
const TRAIL_HEIGHT_M = 0.004;

/** A floating floor with a red edge and the markings of one track or parking lot. */
export function buildGround({ pieces, bounds }: TrackShape): THREE.Group {
  const size = bounds.size + 2 * MARGIN_M;
  const ground = new THREE.Group();

  const floor = new THREE.Mesh(
    new THREE.BoxGeometry(size, size, THICKNESS_M),
    new THREE.MeshStandardMaterial({ color: "#26292e", roughness: 0.9, envMapIntensity: 0.5 }),
  );
  floor.position.set(bounds.x, bounds.y, -THICKNESS_M / 2);
  floor.receiveShadow = true;

  const half = size / 2;
  const edge = new THREE.LineLoop(
    new THREE.BufferGeometry().setFromPoints(
      [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([x, y]) => new THREE.Vector3(x * half, y * half, 0)),
    ),
    new THREE.LineBasicMaterial({ color: "#e0182d" }),
  );
  edge.position.set(bounds.x, bounds.y, 0.001);
  const rim = new THREE.Mesh(
    new THREE.BoxGeometry(size + 0.03, size + 0.03, 0.025),
    new THREE.MeshBasicMaterial({ color: "#c41226" }),
  );
  rim.position.set(bounds.x, bounds.y, -0.014);

  ground.add(rim, floor, edge, paint(pieces, "#e9ebee", LINE_HEIGHT_M));
  return ground;
}

/** The space where a car should park. */
export const buildSpace = (corners: Point[], colour: string): THREE.Mesh =>
  paint([corners], colour, SPACE_HEIGHT_M);

/** Four-sided pieces of paint on the floor. */
function paint(pieces: Point[][], color: string, height: number): THREE.Mesh {
  const corners = pieces.flatMap(([a, b, c, d]) => [a, b, c, a, c, d]);
  return new THREE.Mesh(
    flatGeometry(corners.flatMap(([x, y]) => [x, y, height])),
    new THREE.MeshBasicMaterial({ color, side: THREE.DoubleSide, toneMapped: false }),
  );
}

/** A ribbon on the floor along a path. Six corners per step, so a part of it can be drawn. */
export function buildTrail(path: Path, width: number, colour: string, opacity: number): THREE.Mesh {
  const corners: number[] = [];
  const edge = (i: number, side: number) => [
    path.x[i] - Math.sin(path.heading[i]) * side * (width / 2),
    path.y[i] + Math.cos(path.heading[i]) * side * (width / 2),
    TRAIL_HEIGHT_M,
  ];
  for (let i = 0; i + 1 < path.count; i++) {
    for (const [step, side] of [[i, 1], [i, -1], [i + 1, -1], [i, 1], [i + 1, -1], [i + 1, 1]]) {
      corners.push(...edge(step, side));
    }
  }
  const look = { color: colour, transparent: true, opacity, depthWrite: false, side: THREE.DoubleSide };
  const trail = new THREE.Mesh(flatGeometry(corners), new THREE.MeshBasicMaterial(look));
  trail.frustumCulled = false;
  return trail;
}

function flatGeometry(corners: number[]): THREE.BufferGeometry {
  const normals = new Float32Array(corners.length);
  for (let i = 2; i < normals.length; i += 3) normals[i] = 1;
  return new THREE.BufferGeometry()
    .setAttribute("position", new THREE.BufferAttribute(new Float32Array(corners), 3))
    .setAttribute("normal", new THREE.BufferAttribute(normals, 3));
}

export function disposeAll(root: THREE.Object3D): void {
  root.traverse((part) => {
    if (part instanceof THREE.Mesh || part instanceof THREE.Line) {
      part.geometry.dispose();
      part.material.dispose();
    }
  });
}
