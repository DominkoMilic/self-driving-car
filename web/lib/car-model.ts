// The 3D car, in its real size: metres, x forward, y left, z up, origin on the floor below the
// centre of the rear axle. The body has the size that sim/obstacles.py assumes.
import * as THREE from "three";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";

export const WHEELBASE_M = 0.17;
export const WHEEL_RADIUS_M = 0.022;
/** Wheel angle at full steering (configs/car.yaml). */
export const MAX_STEER_RAD = (25 * Math.PI) / 180;

const HALF_WIDTH_M = 0.08;
const ARCH_RADIUS_M = 0.026;
const WHEEL_WIDTH_M = 0.022;
const WHEEL_SIDE_M = HALF_WIDTH_M - WHEEL_WIDTH_M / 2;

const BLACK = "#101113";
const RUBBER = "#1b1c1f";
const RIM = "#8d949b";

export type CarParts = {
  /** Painted in the colour of the car. */
  paint: THREE.BufferGeometry;
  /** Glass, trim and rear wheels, with their own colours. */
  dark: THREE.BufferGeometry;
  lights: THREE.BufferGeometry;
  /** One front wheel, around its own centre. */
  wheel: THREE.BufferGeometry;
};

export function buildCar(): CarParts {
  const rearWheels = [1, -1].map((side) =>
    buildWheel().translate(0, side * WHEEL_SIDE_M, WHEEL_RADIUS_M),
  );
  return {
    paint: merge([buildBody()]),
    dark: merge([
      buildCabin(),
      box(0.03, 0.15, 0.006, 0.2, 0, 0.011, BLACK), // front splitter
      box(0.012, 0.1, 0.014, -0.042, 0, 0.022, BLACK), // rear diffuser
      box(0.008, 0.136, 0.011, -0.046, 0, 0.043, BLACK), // rear panel behind the lights
      box(0.1, 0.006, 0.008, 0.085, 0.077, 0.014, BLACK), // side skirts
      box(0.1, 0.006, 0.008, 0.085, -0.077, 0.014, BLACK),
      ...rearWheels,
    ]),
    lights: merge([
      box(0.012, 0.028, 0.003, 0.198, 0.046, 0.039, "#ffffff"),
      box(0.012, 0.028, 0.003, 0.198, -0.046, 0.039, "#ffffff"),
      box(0.004, 0.126, 0.003, -0.0505, 0, 0.045, "#ff2a2a"),
    ]),
    wheel: merge([buildWheel()]),
  };
}

function buildBody(): THREE.BufferGeometry {
  const side = new THREE.Shape();
  side.moveTo(-0.034, 0.014);
  side.lineTo(-0.044, 0.032);
  side.lineTo(-0.047, 0.05);
  side.lineTo(-0.038, 0.056);
  side.quadraticCurveTo(0.0, 0.061, 0.04, 0.052);
  side.lineTo(0.11, 0.05);
  side.quadraticCurveTo(0.16, 0.055, 0.19, 0.041);
  side.lineTo(0.217, 0.021);
  side.lineTo(0.215, 0.012);
  for (const axle of [WHEELBASE_M, 0]) {
    const reach = Math.sqrt(ARCH_RADIUS_M ** 2 - (WHEEL_RADIUS_M - 0.012) ** 2);
    const angle = Math.atan2(0.012 - WHEEL_RADIUS_M, reach);
    side.absarc(axle, WHEEL_RADIUS_M, ARCH_RADIUS_M, angle, Math.PI - angle, false);
  }
  // Narrower at the nose, at the waist between the wheels, and towards the top
  return shaped(extrude(side, 2 * HALF_WIDTH_M), (x, z) => {
    const nose = Math.max(0, (x - 0.17) / 0.05);
    const waist = Math.max(0, 1 - ((x - 0.085) / 0.05) ** 2);
    const top = Math.max(0, (z - 0.03) / 0.03);
    return 1 - 0.18 * nose ** 2 - 0.05 * waist - 0.16 * top;
  });
}

function buildCabin(): THREE.BufferGeometry {
  const side = new THREE.Shape();
  side.moveTo(-0.03, 0.054);
  side.quadraticCurveTo(0.005, 0.073, 0.045, 0.078);
  side.quadraticCurveTo(0.08, 0.078, 0.15, 0.05);
  const cabin = shaped(extrude(side, 0.122), (x, z) => {
    const ends = ((x - 0.06) / 0.09) ** 2; // like a drop, seen from above
    return 1 - 0.3 * Math.max(0, (z - 0.05) / 0.028) - 0.3 * Math.min(ends, 1);
  });
  return coloured(cabin, BLACK);
}

function buildWheel(): THREE.BufferGeometry {
  const tyre = new THREE.CylinderGeometry(WHEEL_RADIUS_M, WHEEL_RADIUS_M, WHEEL_WIDTH_M, 24);
  const rim = new THREE.CylinderGeometry(0.014, 0.014, WHEEL_WIDTH_M + 0.001, 5);
  return merge([coloured(tyre, RUBBER), coloured(rim, RIM)]);
}

/** Turns a side view, drawn in x and z, into a solid of the given width around y = 0. */
function extrude(side: THREE.Shape, width: number): THREE.BufferGeometry {
  const bevel = 0.003;
  const solid = new THREE.ExtrudeGeometry(side, {
    depth: width - 2 * bevel,
    bevelThickness: bevel,
    bevelSize: bevel,
    bevelSegments: 2,
  });
  return solid.rotateX(Math.PI / 2).translate(0, width / 2 - bevel, 0);
}

/** Changes the width of a solid depending on the place along it. */
function shaped(
  solid: THREE.BufferGeometry,
  width: (x: number, z: number) => number,
): THREE.BufferGeometry {
  const p = solid.getAttribute("position");
  for (let i = 0; i < p.count; i++) p.setY(i, p.getY(i) * width(p.getX(i), p.getZ(i)));
  solid.computeVertexNormals();
  return solid;
}

function box(
  length: number, width: number, height: number, x: number, y: number, z: number, colour: string,
): THREE.BufferGeometry {
  return coloured(new THREE.BoxGeometry(length, width, height).translate(x, y, z), colour);
}

function coloured(geometry: THREE.BufferGeometry, colour: string): THREE.BufferGeometry {
  const { r, g, b } = new THREE.Color(colour);
  const count = geometry.getAttribute("position").count;
  const colours = new Float32Array(count * 3);
  for (let i = 0; i < count; i++) colours.set([r, g, b], 3 * i);
  return geometry.setAttribute("color", new THREE.BufferAttribute(colours, 3));
}

function merge(geometries: THREE.BufferGeometry[]): THREE.BufferGeometry {
  const plain = geometries.map((g) => (g.index ? g.toNonIndexed() : g));
  for (const g of plain) g.deleteAttribute("uv");
  return mergeGeometries(plain);
}
