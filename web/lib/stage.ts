// The 3D view. It shows the same scene as the map, from the same recorded positions.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";
import { CarSet } from "./car-set.ts";
import { BLUE_LINE, PARKED_COLOUR, WANTED_COLOUR } from "./draw-map.ts";
import { buildGround, buildSpace, buildTrail, disposeAll } from "./ground.ts";
import { cornersOf, parkedPose } from "./lot.ts";
import { obstaclesOf, raysOf, type Layers } from "./obstacles.ts";
import { warningsOf } from "./parking-aid.ts";
import { CAR_COLOUR, type Scene } from "./player.ts";
import type { Pose, Replay } from "./replay.ts";
import { buildObstacles, LevelRing, RayFan } from "./sensor-view.ts";
import { Smoke } from "./smoke.ts";
import { failed } from "./types.ts";

export type CameraMode = "free" | "follow" | "driver";

export type Shown = {
  scene: Scene;
  /** Playback time in seconds. */
  time: number;
  mode: CameraMode;
  /** Index of the scene item that the camera follows. */
  followed: number;
  layers: Layers;
};

const MAX_PIXEL_RATIO = 2;
const FREE_FOV = 38;
const WHITE = "#ffffff";
const SHORT_TRAIL = 20;
/** Size of most tracks. The overview of a parking lot is nearer by as much as it is smaller. */
const USUAL_SIZE_M = 6;

const CLICK_RADIUS_PX = 32;
const LABEL_SPACE_PX = [44, 22];
const FAINT_OPACITY = 0.2;
/** Cars this close to the followed one overlap it. Each drove alone, so they never collided. */
const OVERLAP_M = 0.3;
/** How fast the camera turns behind a car, per second. */
const TURN_RATE = 3;

export class Stage {
  private readonly renderer: THREE.WebGLRenderer;
  private readonly world = new THREE.Scene();
  private readonly camera = new THREE.PerspectiveCamera(FREE_FOV, 1, 0.02, 60);
  private readonly controls: OrbitControls;
  private readonly replay: Replay;

  private scene: Scene | null = null;
  private content = new THREE.Group();
  /** Both hold every car of the scene. A car is shown in one of them and hidden in the other. */
  private solid: CarSet | null = null;
  private faint: CarSet | null = null;
  private trails: THREE.Mesh[] = [];
  private labels: (THREE.Sprite | null)[] = [];
  private parked: CarSet | null = null;
  /** Of the floor, in metres. */
  private size = 0;
  private middle: [number, number] = [0, 0];
  private lotInView = false;
  private smoke: Smoke | null = null;
  private readonly sun = new THREE.DirectionalLight("#ffffff", 1.1);
  private readonly lamp = new THREE.SpotLight("#fff4e6", 60, 0, 0.75, 1); // brighter in the middle
  private obstacles = new THREE.Group();
  private rays: RayFan | null = null;
  private levels: LevelRing[] = [];
  private poses: Pose[] = [];

  private mode: CameraMode | null = null;
  private followed = -1;
  private heading = 0;

  constructor(canvas: HTMLCanvasElement, replay: Replay) {
    this.replay = replay;
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
    this.renderer.shadowMap.enabled = true;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.world.background = new THREE.Color("#050608");
    const pmrem = new THREE.PMREMGenerator(this.renderer);
    this.world.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    this.world.environmentIntensity = 0.3;
    pmrem.dispose();

    const sun = this.sun;
    
    sun.castShadow = true;
    sun.shadow.mapSize.set(2048, 2048);
    sun.shadow.normalBias = 0.004;
    this.world.add(sun, sun.target, this.lamp, this.lamp.target, this.content);

    this.camera.up.set(0, 0, 1);
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.controls.maxPolarAngle = 0.49 * Math.PI; // never below the floor
    this.controls.minDistance = 0.3;
    this.controls.maxDistance = 16;
  }

  /** Draws one picture. `clock` and `elapsed` are real seconds. */
  draw({ scene, time, mode, followed, layers }: Shown, clock: number, elapsed: number): void {
    this.resize();
    if (scene !== this.scene) this.build(scene);
    this.poses = scene.items.map(({ drive }) => this.replay.pose(drive, time));
    this.placeCars(scene, mode, followed, clock);
    this.obstacles.visible = layers.obstacles;
    this.rays!.visible = layers.rays;
    if (layers.rays) {
      this.rays!.update(scene.items.flatMap(({ drive }) => raysOf(this.replay, drive, time)));
    }
    this.levels.forEach((ring, i) => {
      ring.visible = layers.levels;
      const { x, y, heading } = this.poses[i];
      ring.position.set(x, y, 0);
      ring.rotation.z = heading;
      ring.update(warningsOf(this.replay, scene.items[i].drive, time), clock);
    });
    this.moveCamera(mode, followed, elapsed);
    this.placeLabels(mode, followed);
    this.renderer.render(this.world, this.camera);
  }

  private resize(): void {
    const { clientWidth: width, clientHeight: height } = this.renderer.domElement;
    const ratio = Math.min(window.devicePixelRatio, MAX_PIXEL_RATIO);
    const size = this.renderer.getSize(new THREE.Vector2());
    if (size.x === width && size.y === height && this.renderer.getPixelRatio() === ratio) return;
    this.renderer.setPixelRatio(ratio);
    this.renderer.setSize(width, height, false);
    this.camera.aspect = width / Math.max(height, 1);
    this.camera.updateProjectionMatrix();
  }

  private build(scene: Scene): void {
    this.clear();
    this.scene = scene;
    const shape = this.replay.shape(scene.track);
    this.content.add(buildGround(shape));
    this.addLot(scene);
    this.size = shape.bounds.size;
    this.middle = [shape.bounds.x, shape.bounds.y];
    this.light(scene);

    this.solid = new CarSet(scene.items.length);
    this.faint = new CarSet(scene.items.length, FAINT_OPACITY);
    this.smoke = new Smoke(scene.items.length);
    this.content.add(this.solid, this.faint, this.smoke);

    this.obstacles = buildObstacles(obstaclesOf(this.replay, scene));
    const zones = scene.items.map(({ drive }) => this.replay.setupOf(drive)?.zones.length ?? 0);
    this.rays = new RayFan(zones.reduce((sum, n) => sum + n, 0));
    const aid = scene.levels && this.replay.aidOf(scene.items[0]?.drive);
    this.levels = aid ? scene.items.map(() => new LevelRing(aid)) : [];
    this.content.add(this.obstacles, this.rays, ...this.levels);

    for (const item of scene.items) {
      const colour = item.colour === CAR_COLOUR ? WHITE : item.colour;
      const [width, opacity] = item.strong ? [0.022, 0.85] : [0.012, 0.45];
      const trail = buildTrail(this.replay.path(item.drive), width, colour, opacity);
      const label = item.label && !item.ghost ? makeLabel(item.label) : null;
      this.trails.push(trail);
      this.labels.push(label);
      this.content.add(trail);
      if (label) this.content.add(label);
    }
  }

  /** A complete drive needs more floor than the tracks, and it does not lie in the middle. */
  private light(scene: Scene): void {
    const large = this.replay.lotOf(scene.track)?.site !== undefined;
    const [x, y] = large ? this.middle : [0, 0];
    const wide = large ? Math.max(this.size / USUAL_SIZE_M, 1) : 1;
    this.sun.position.set(x - 3 * wide, y + 2.5 * wide, 7 * wide);
    this.sun.target.position.set(x, y, 0);
    const reach = 4.2 * wide;
    Object.assign(this.sun.shadow.camera, {
      left: -reach, right: reach, top: reach, bottom: -reach, near: 1, far: 15 * wide,
    });
    this.sun.shadow.camera.updateProjectionMatrix();
    this.lamp.position.set(x, y, 5.5 * wide);
    this.lamp.intensity = 60 * wide ** 2;
    this.lamp.target.position.set(x, y, 0);
  }

  /** The wanted space and the parked cars of a parking lot. */
  private addLot(scene: Scene): void {
    const lot = this.replay.lotOf(scene.track);
    const middle = this.replay.parking[0]?.meta.aid.body[0] ?? 0;
    if (!lot) return;
    this.content.add(buildSpace(cornersOf(lot.wanted), WANTED_COLOUR));
    for (const part of lot.site?.line ?? []) this.content.add(buildSpace(cornersOf(part), BLUE_LINE));
    this.parked = new CarSet(lot.parked.length);
    lot.parked.forEach((box, i) => {
      this.parked!.place(i, parkedPose(box, middle));
      this.parked!.colour(i, new THREE.Color(PARKED_COLOUR));
    });
    this.content.add(this.parked);
  }

  private placeCars(scene: Scene, mode: CameraMode, followed: number, clock: number): void {
    const main = mode === "follow" ? this.poses[followed] : undefined;
    const smoking: Pose[] = [];
    scene.items.forEach((item, i) => {
      const pose = this.poses[i];
      const crashed = pose.done && failed(item.drive);
      const overlaps =
        main !== undefined && i !== followed && Math.hypot(pose.x - main.x, pose.y - main.y) < OVERLAP_M;
      const [shown, other] =
        item.ghost || overlaps ? [this.faint!, this.solid!] : [this.solid!, this.faint!];
      other.hide(i);
      // The camera of a car never saw another car, because each one drove alone
      if (mode === "driver") shown.hide(i);
      else shown.place(i, pose);
      const colour = new THREE.Color(item.colour === CAR_COLOUR ? WHITE : item.colour);
      if (crashed && !item.strong) colour.multiplyScalar(0.35);
      shown.colour(i, colour);
      if (crashed && mode !== "driver") smoking.push(pose);

      const first = item.strong ? 0 : Math.max(0, pose.step - SHORT_TRAIL);
      this.trails[i].geometry.setDrawRange(6 * first, 6 * (pose.step - first));
      this.trails[i].visible = item.strong || !crashed;
    });
    const { y: height } = this.renderer.getDrawingBufferSize(new THREE.Vector2());
    const pixels = height / (2 * Math.tan(THREE.MathUtils.degToRad(this.camera.fov) / 2));
    this.smoke!.update(smoking, clock, pixels);
  }

  /** Where names would overlap, the followed car keeps its name, then the last one. */
  private placeLabels(mode: CameraMode, followed: number): void {
    this.camera.updateMatrixWorld();
    const { clientWidth: width, clientHeight: height } = this.renderer.domElement;
    const placed: THREE.Vector3[] = [];
    const order = [...this.labels.keys()].reverse();
    if (mode === "follow") order.unshift(followed);
    for (const i of new Set(order)) {
      const label = this.labels[i];
      if (!label) continue;
      const { x, y } = this.poses[i];
      label.position.set(x, y, 0.2);
      const seen = label.position.clone().project(this.camera);
      const overlaps = placed.some(
        (p) =>
          (Math.abs(p.x - seen.x) * width) / 2 < LABEL_SPACE_PX[0] &&
          (Math.abs(p.y - seen.y) * height) / 2 < LABEL_SPACE_PX[1],
      );
      label.visible = mode !== "driver" && !overlaps;
      if (label.visible) placed.push(seen);
    }
  }

  private moveCamera(mode: CameraMode, followed: number, elapsed: number): void {
    const pose = this.poses[followed];
    const fresh = mode !== this.mode || (mode !== "free" && followed !== this.followed);
    this.mode = mode;
    this.followed = followed;
    this.controls.enabled = mode !== "driver";
    if (mode === "driver" && pose) return this.sitInCar(pose);
    const moved = mode === "free" && this.isLot() !== this.lotInView;
    if (fresh || moved) {
      this.setLens(FREE_FOV);
      if (mode === "follow" && pose) this.goBehind(pose);
      else this.goToOverview();
    }
    if (mode === "follow" && pose) this.stayWith(pose, elapsed);
    this.controls.update();
  }

  private isLot(): boolean {
    return this.scene !== null && this.replay.lotOf(this.scene.track) !== undefined;
  }

  private goToOverview(): void {
    const narrow = this.camera.aspect < 1.2 ? 1.08 : 0.95; // a narrow picture needs more distance
    const lot = this.isLot();
    const away = narrow * (lot ? this.size / USUAL_SIZE_M : 1);
    const [x, y] = lot ? this.middle : [0, 0];
    this.lotInView = lot;
    this.controls.target.set(x, y, -0.2 * away);
    this.camera.position.set(x + 3.2 * away, y - 7.6 * away, 5.4 * away);
  }

  private goBehind(pose: Pose): void {
    const [cos, sin] = [Math.cos(pose.heading), Math.sin(pose.heading)];
    this.heading = pose.heading;
    this.controls.target.set(pose.x, pose.y, 0.05);
    this.camera.position.set(pose.x - 1.05 * cos, pose.y - 1.05 * sin, 0.5);
  }

  /** Moves and turns with the car. Dragging still changes the angle and the distance. */
  private stayWith(pose: Pose, elapsed: number): void {
    const wanted = pose.heading - this.heading;
    const short = Math.atan2(Math.sin(wanted), Math.cos(wanted));
    const turn = short * (1 - Math.exp(-TURN_RATE * elapsed));
    this.heading += turn;
    const offset = this.camera.position.clone().sub(this.controls.target);
    offset.applyAxisAngle(this.camera.up, turn);
    this.controls.target.set(pose.x, pose.y, 0.05);
    this.camera.position.copy(this.controls.target).add(offset);
  }

  /** The place, tilt and vertical angle of the car's own camera. */
  private sitInCar(pose: Pose): void {
    const c = this.replay.meta.camera;
    const [cos, sin] = [Math.cos(pose.heading), Math.sin(pose.heading)];
    this.setLens(THREE.MathUtils.radToDeg(2 * Math.atan(c.rows / 2 / c.focal)));
    this.camera.position.set(pose.x + c.forward * cos, pose.y + c.forward * sin, c.height);
    this.camera.lookAt(
      this.camera.position.x + cos,
      this.camera.position.y + sin,
      c.height - Math.tan(c.pitch),
    );
  }

  private setLens(fov: number): void {
    if (this.camera.fov === fov) return;
    this.camera.fov = fov;
    this.camera.updateProjectionMatrix();
  }

  /** The scene item nearest to a place in the picture, in pixels of the page. */
  itemAt(x: number, y: number): number | undefined {
    const { clientWidth: width, clientHeight: height } = this.renderer.domElement;
    let nearest: number | undefined;
    let radius = CLICK_RADIUS_PX;
    this.poses.forEach((pose, i) => {
      const middle = pose.x + 0.085 * Math.cos(pose.heading);
      const p = new THREE.Vector3(middle, pose.y + 0.085 * Math.sin(pose.heading), 0.04);
      p.project(this.camera);
      if (p.z > 1) return; // behind the camera
      const distance = Math.hypot(((p.x + 1) / 2) * width - x, ((1 - p.y) / 2) * height - y);
      if (distance < radius) [nearest, radius] = [i, distance];
    });
    return nearest;
  }

  private clear(): void {
    this.smoke?.dispose();
    this.solid?.dispose();
    this.faint?.dispose();
    this.parked?.dispose();
    for (const label of this.labels) {
      label?.material.map?.dispose();
      label?.material.dispose();
    }
    if (this.solid && this.faint && this.smoke) {
      this.content.remove(this.solid, this.faint, this.smoke);
    }
    if (this.parked) this.content.remove(this.parked);
    this.parked = null;
    disposeAll(this.content);
    this.content.clear();
    this.trails = [];
    this.labels = [];
  }

  dispose(): void {
    this.clear();
    this.world.environment?.dispose();
    this.controls.dispose();
    this.renderer.dispose();
  }
}

/** A name that keeps its size on the screen. */
function makeLabel(text: string): THREE.Sprite {
  const canvas = document.createElement("canvas");
  const g = canvas.getContext("2d")!;
  const font = "600 44px Barlow, Arial, sans-serif";
  g.font = font;
  canvas.width = Math.ceil(g.measureText(text).width) + 20;
  canvas.height = 60;
  g.font = font; // resizing resets it
  g.textBaseline = "middle";
  g.lineWidth = 10;
  g.lineJoin = "round";
  g.strokeStyle = "#101113";
  g.fillStyle = "#ffffff";
  g.strokeText(text, 10, 31);
  g.fillText(text, 10, 31);
  const map = new THREE.CanvasTexture(canvas);
  map.colorSpace = THREE.SRGBColorSpace;
  const label = new THREE.Sprite(
    new THREE.SpriteMaterial({ map, sizeAttenuation: false, depthTest: false, toneMapped: false }),
  );
  const height = 0.034;
  label.scale.set((height * canvas.width) / canvas.height, height, 1);
  label.center.set(0.5, -0.1);
  return label;
}
