import * as THREE from "three";

const PUFFS = 9;
const LIFE_S = 2.2;

const VERTEX = `
attribute float size;
attribute float alpha;
uniform float pixels;
varying float vAlpha;
void main() {
  vec4 seen = modelViewMatrix * vec4(position, 1.0);
  vAlpha = alpha;
  gl_PointSize = size * pixels / -seen.z;
  gl_Position = projectionMatrix * seen;
}`;
const FRAGMENT = `
varying float vAlpha;
void main() {
  float r = 2.0 * length(gl_PointCoord - 0.5);
  float soft = 1.0 - smoothstep(0.0, 1.0, r);
  gl_FragColor = vec4(vec3(0.86, 0.88, 0.9), vAlpha * soft);
}`;

/** Smoke above cars that left the road. Decoration: it only marks where a run ended. */
export class Smoke extends THREE.Points<THREE.BufferGeometry, THREE.ShaderMaterial> {
  constructor(cars: number) {
    const geometry = new THREE.BufferGeometry();
    for (const [name, width] of [["position", 3], ["size", 1], ["alpha", 1]] as const) {
      const values = new Float32Array(cars * PUFFS * width);
      geometry.setAttribute(name, new THREE.BufferAttribute(values, width));
    }
    super(
      geometry,
      new THREE.ShaderMaterial({
        vertexShader: VERTEX,
        fragmentShader: FRAGMENT,
        uniforms: { pixels: { value: 1 } },
        transparent: true,
        depthWrite: false,
      }),
    );
    this.frustumCulled = false;
  }

  /** `clock` runs in seconds and keeps the smoke moving, also when the cars stand still. */
  update(places: { x: number; y: number }[], clock: number, pixels: number): void {
    const { position, size, alpha } = this.geometry.attributes;
    this.material.uniforms.pixels.value = pixels;
    places.forEach(({ x, y }, car) => {
      for (let p = 0; p < PUFFS; p++) {
        const i = car * PUFFS + p;
        const age = (clock / LIFE_S + p / PUFFS + car * 0.37) % 1;
        const away = 2.4 * (i % 7) + car; // another direction for every puff
        position.setXYZ(
          i,
          x + Math.cos(away) * 0.1 * age,
          y + Math.sin(away) * 0.1 * age,
          0.06 + 0.42 * age,
        );
        size.setX(i, 0.07 + 0.24 * age);
        alpha.setX(i, 0.42 * Math.min(8 * age, 1) * (1 - age));
      }
    });
    this.geometry.setDrawRange(0, places.length * PUFFS);
    for (const attribute of [position, size, alpha]) attribute.needsUpdate = true;
  }

  dispose(): void {
    this.geometry.dispose();
    this.material.dispose();
  }
}
