// Plays back drives that the Python simulator recorded. Nothing is simulated here.
// The data comes from data.js, made by tools/build_replay.py.
"use strict";
{
  const $ = (id) => document.getElementById(id);

  const PALE = "#c4d3dc", BEST = "#ffcf1f", GHOST = "#ffffff";
  // Early to late: dark violet, red, yellow. Lightness rises, so the order is visible
  // without telling the hues apart.
  const RAMP = [[126, 87, 194], [190, 75, 170], [232, 92, 110], [250, 140, 70], [255, 225, 70]];

  let D; // everything except the paths
  let steps, stepCount; // the paths, see class Steps in build_replay.py
  const paths = new Map();
  const state = {
    source: "evolution", view: "all", gen: 0, car: 0, track: 0, time: 0,
    playing: false, speed: 1, ghost: false, auto: false, shown: new Set(),
  };
  let scene = { drives: [], duration: 0, seed: 0 };
  let trackImage = null;

  // ---------- data ----------
  async function unzip(text) {
    const bytes = Uint8Array.from(atob(text), (c) => c.charCodeAt(0));
    const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
    return new Response(stream).arrayBuffer();
  }

  function pathOf(drive) {
    const [first, count, x0, y0, h0] = drive.path;
    if (paths.has(first)) return paths.get(first);
    const x = new Float32Array(count), y = new Float32Array(count);
    const heading = new Float32Array(count), steering = new Float32Array(count);
    let px = x0, py = y0, ph = h0, vx = 0, vy = 0, vh = 0;
    for (let i = 0; i < count; i++) {
      const at = first + i;
      px += vx += steps[at];
      py += vy += steps[stepCount + at];
      ph += vh += steps[2 * stepCount + at];
      x[i] = px / 1000; y[i] = py / 1000; heading[i] = ph * D.headingStep;
      steering[i] = steps[3 * stepCount + at] / D.steeringSteps;
    }
    const path = { count, x, y, heading, steering };
    paths.set(first, path);
    return path;
  }

  /** Position at a time in seconds, between the recorded steps. */
  function poseAt(drive, time) {
    const p = pathOf(drive);
    const at = Math.min(time / D.period, p.count - 1);
    const i = Math.floor(at), j = Math.min(i + 1, p.count - 1), f = at - i;
    const mix = (a) => a[i] + (a[j] - a[i]) * f;
    return { x: mix(p.x), y: mix(p.y), heading: mix(p.heading), steering: p.steering[i], step: i, done: at >= p.count - 1 };
  }

  const isEvolution = () => state.source === "evolution";
  const showcase = () => D.showcase[state.source];
  const unit = () => (isEvolution() ? "Generation" : "Round");
  const genCount = () => showcase().length;
  /** The cars of the selected generation. A training round has one: the network itself. */
  const carsOf = (gen) => (isEvolution() ? D.generations[gen].cars : [{ ...showcase()[gen], parents: [] }]);
  const bestIndex = (cars) => cars.reduce((b, c, i) => (c.score > cars[b].score ? i : b), 0);

  function genColour(gen) {
    const at = (gen / Math.max(genCount() - 1, 1)) * (RAMP.length - 1);
    const i = Math.min(Math.floor(at), RAMP.length - 2);
    return `rgb(${RAMP[i].map((c, k) => Math.round(c + (RAMP[i + 1][k] - c) * (at - i))).join()})`;
  }

  // ---------- track ----------
  function trackShape(seed) {
    const track = D.tracks[seed];
    if (track.at) return track;
    const n = track.points.length / 2;
    const xs = [], ys = [], along = [0];
    for (let i = 0; i <= n; i++) {
      xs.push(track.points[2 * (i % n)] / 1000);
      ys.push(track.points[2 * (i % n) + 1] / 1000);
      if (i) along.push(along[i - 1] + Math.hypot(xs[i] - xs[i - 1], ys[i] - ys[i - 1]));
    }
    const normal = xs.map((_, i) => {
      const a = (i - 1 + n) % n, b = (i + 1) % n;
      const dx = xs[b] - xs[a], dy = ys[b] - ys[a], l = Math.hypot(dx, dy);
      return [-dy / l, dx / l];
    });
    /** Point at a distance along the centre line and an offset to its left. */
    track.at = (distance, left) => {
      const total = along[n], d = ((distance % total) + total) % total;
      let i = Math.min(Math.floor((d / total) * n), n - 1);
      while (along[i] > d) i--;
      while (along[i + 1] < d) i++;
      const f = (d - along[i]) / (along[i + 1] - along[i]);
      const nx = normal[i][0] + (normal[i + 1][0] - normal[i][0]) * f;
      const ny = normal[i][1] + (normal[i + 1][1] - normal[i][1]) * f;
      return [xs[i] + (xs[i + 1] - xs[i]) * f + nx * left, ys[i] + (ys[i + 1] - ys[i]) * f + ny * left];
    };
    track.total = along[n];
    // White markings as small four-sided pieces
    const pieces = [];
    const strip = (from, to, left, right, count) => {
      for (let i = 0; i < count; i++) {
        const a = from + ((to - from) * i) / count, b = from + ((to - from) * (i + 1)) / count;
        pieces.push([track.at(a, left), track.at(b, left), track.at(b, right), track.at(a, right)]);
      }
    };
    const r = D.road, outer = r.width / 2;
    strip(0, track.total, outer, outer - r.edge, n);
    strip(0, track.total, r.edge - outer, -outer, n);
    const dashes = Math.round(track.total / (r.dash + r.gap)), period = track.total / dashes;
    for (let i = 0; i < dashes; i++) {
      strip(i * period, i * period + (period * r.dash) / (r.dash + r.gap), r.center / 2, -r.center / 2, 5);
    }
    track.pieces = pieces;
    return track;
  }

  function fillPieces(g, polygons) {
    g.beginPath();
    for (const p of polygons) {
      p.forEach(([x, y], i) => (i ? g.lineTo(x, y) : g.moveTo(x, y)));
      g.closePath();
    }
    g.fill();
  }

  // ---------- map ----------
  const map = $("map"), mapG = map.getContext("2d");
  let view = { x: 0, y: 0, size: 1 }; // the square of floor that the map shows, in metres
  const toMap = (x, y) => [((x - view.x) / view.size + 0.5) * map.width, (0.5 - (y - view.y) / view.size) * map.width];

  function drawTrackImage() {
    const p = D.tracks[scene.seed].points, xs = p.filter((_, i) => i % 2 === 0), ys = p.filter((_, i) => i % 2);
    const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)].map((v) => v / 1000);
    view = { x: (x0 + x1) / 2, y: (y0 + y1) / 2, size: Math.max(x1 - x0, y1 - y0) + 2 * D.road.width };
    trackImage = document.createElement("canvas");
    trackImage.width = trackImage.height = map.width;
    const g = trackImage.getContext("2d");
    g.fillStyle = "#505354";
    g.fillRect(0, 0, map.width, map.width);
    g.fillStyle = "#f2f2f2";
    fillPieces(g, trackShape(scene.seed).pieces.map((p) => p.map(([x, y]) => toMap(x, y))));
  }

  let labels = []; // names to draw in this frame
  function drawCar(item, time) {
    const { drive, colour, strong, label, ghost } = item;
    const path = pathOf(drive), pose = poseAt(drive, time);
    const px = map.width / (map.clientWidth || map.width); // one pixel of the page
    const crashed = pose.done && drive.end !== "finished";
    mapG.strokeStyle = mapG.fillStyle = colour;
    mapG.globalAlpha = ghost ? 0.75 : crashed && !strong ? 0.45 : 1;
    // Trail: whole path for highlighted cars, the last second for the others
    const from = strong ? 0 : Math.max(0, pose.step - 20);
    mapG.lineWidth = (strong ? 2.5 : 1.5) * px;
    if (!crashed || strong) {
      mapG.beginPath();
      for (let i = from; i <= pose.step; i++) mapG.lineTo(...toMap(path.x[i], path.y[i]));
      mapG.lineTo(...toMap(pose.x, pose.y));
      mapG.stroke();
    }
    const [x, y] = toMap(pose.x, pose.y), size = (strong ? 11 : 8) * px;
    mapG.save();
    mapG.translate(x, y);
    if (crashed) {
      const s = size * 0.55;
      mapG.lineWidth = 2.5 * px;
      mapG.beginPath();
      mapG.moveTo(-s, -s); mapG.lineTo(s, s); mapG.moveTo(-s, s); mapG.lineTo(s, -s);
      mapG.stroke();
    } else {
      mapG.rotate(-pose.heading);
      mapG.beginPath();
      mapG.moveTo(size, 0); mapG.lineTo(-size * 0.7, size * 0.65); mapG.lineTo(-size * 0.7, -size * 0.65);
      mapG.closePath();
      mapG.lineWidth = 2 * px;
      mapG.strokeStyle = "#2c2e2f";
      mapG.stroke();
      ghost ? ((mapG.strokeStyle = colour), mapG.stroke()) : mapG.fill();
    }
    mapG.restore();
    mapG.globalAlpha = 1;
    if (label) labels.push([label, x, y]);
  }

  /** Names go on top of all cars. Where they would overlap, the last drawn car keeps its name. */
  function drawLabels() {
    const px = map.width / (map.clientWidth || map.width), placed = [];
    mapG.font = `600 ${14 * px}px Barlow, Arial, sans-serif`;
    mapG.lineWidth = 4 * px;
    mapG.strokeStyle = "#2c2e2f";
    mapG.fillStyle = "#ffffff";
    for (const [text, x, y] of labels.reverse()) {
      if (placed.some(([a, b]) => Math.abs(a - x) < 90 * px && Math.abs(b - y) < 18 * px)) continue;
      placed.push([x, y]);
      const left = Math.min(x + 12 * px, map.width - mapG.measureText(text).width - 6 * px);
      mapG.strokeText(text, left, y - 8 * px);
      mapG.fillText(text, left, y - 8 * px);
    }
  }

  // ---------- camera ----------
  const camera = $("camera"), cameraG = camera.getContext("2d");
  function drawCamera(drive, time) {
    const c = D.camera, pose = poseAt(drive, time), scale = camera.width / c.width;
    const cos = Math.cos(pose.heading), sin = Math.sin(pose.heading);
    const cp = Math.cos(c.pitch), sp = Math.sin(c.pitch), near = 0.02;
    // Camera coordinates: right, down, depth
    const toCamera = ([x, y]) => {
      const dx = x - pose.x, dy = y - pose.y;
      const ahead = dx * cos + dy * sin - c.forward, left = dy * cos - dx * sin;
      return [-left, c.height * cp - ahead * sp, ahead * cp + c.height * sp];
    };
    const toPixel = ([r, d, z]) => [
      (c.width / 2 + (c.focal * r) / z) * scale, (c.rows / 2 + (c.focal * d) / z) * scale,
    ];
    const horizon = (c.rows / 2 - c.focal * Math.tan(c.pitch)) * scale;
    cameraG.fillStyle = "#96a5b4";
    cameraG.fillRect(0, 0, camera.width, horizon);
    cameraG.fillStyle = "#5f5f5f";
    cameraG.fillRect(0, horizon, camera.width, camera.height - horizon);
    cameraG.fillStyle = "#f0f0f0";
    const polygons = [];
    for (const piece of trackShape(drive.track).pieces) {
      const points = piece.map(toCamera);
      if (points.every((p) => p[2] <= near)) continue;
      const clipped = [];
      points.forEach((a, i) => { // cut off what is behind the camera
        const b = points[(i + 1) % 4];
        if (a[2] > near) clipped.push(a);
        if (a[2] > near !== b[2] > near) {
          const f = (near - a[2]) / (b[2] - a[2]);
          clipped.push(a.map((v, k) => v + (b[k] - v) * f));
        }
      });
      polygons.push(clipped.map(toPixel));
    }
    fillPieces(cameraG, polygons);
    cameraG.strokeStyle = BEST;
    cameraG.lineWidth = 2;
    cameraG.strokeRect(1, c.crop[0] * scale, camera.width - 2, (c.crop[1] - c.crop[0]) * scale);
    const middle = camera.width / 2, y = camera.height - 34; // steering bar
    cameraG.strokeStyle = "#d8d8d8";
    cameraG.strokeRect(middle - 160, y, 320, 16);
    cameraG.fillStyle = BEST;
    cameraG.fillRect(middle, y, -pose.steering * 160, 16);
  }

  // ---------- scene ----------
  function buildScene() {
    const cars = carsOf(state.gen);
    state.car = Math.min(state.car, cars.length - 1);
    // The shared tracks are more than the tracks of one generation
    const count = (state.view === "best" ? showcase()[0] : cars[0]).drives.length;
    state.track = Math.min(state.track, count - 1);
    let items, expert;
    if (state.view === "best") {
      items = [...state.shown].sort((a, b) => a - b).map((gen) => ({
        drive: showcase()[gen].drives[state.track], colour: genColour(gen), strong: state.shown.size <= 12,
        label: state.shown.size <= 12 ? String(gen) : "", gen,
      }));
      expert = D.showcase.expert.drives[state.track];
    } else {
      const best = bestIndex(cars);
      const one = state.view === "one";
      items = cars.map((car, i) => ({
        drive: car.drives[state.track], car: i, strong: one || i === best,
        colour: i === best ? BEST : one ? "#ff9a5c" : PALE, label: one ? "" : i === best ? `best: car ${i}` : "",
      }));
      items = one ? [items[state.car]] : [...items.filter((_, i) => i !== best), items[best]];
      expert = (isEvolution() ? D.generations[state.gen].expert : D.showcase.expert.drives)[state.track];
    }
    const seed = expert.track;
    if (state.ghost) items.unshift({ drive: expert, colour: GHOST, ghost: true, label: "automatic driver" });
    const duration = Math.max(1, ...items.map((i) => (i.drive.path[1] - 1) * D.period));
    if (seed !== scene.seed) trackImage = null;
    scene = { drives: items, duration, seed };
    state.time = Math.min(state.time, duration);
  }

  function drawFrame() {
    if (!trackImage || trackImage.width !== map.width) drawTrackImage();
    mapG.drawImage(trackImage, 0, 0);
    labels = [];
    for (const item of scene.drives) drawCar(item, state.time);
    drawLabels();
    if (state.view === "one") drawCamera(carsOf(state.gen)[state.car].drives[state.track], state.time);
    $("time").value = Math.round((state.time / scene.duration) * 1000);
    $("clock").value = `${state.time.toFixed(1)} s`;
    const count = { driving: 0, finished: 0, crashed: 0 };
    for (const { drive, ghost } of scene.drives) {
      if (ghost) continue;
      const done = state.time >= (drive.path[1] - 1) * D.period - 1e-6;
      count[!done ? "driving" : drive.end === "finished" ? "finished" : "crashed"]++;
    }
    $("status").textContent = state.view === "one"
      ? count.driving ? "Driving" : count.finished ? "Finished the lap" : "Left the road"
      : `${count.driving} driving, ${count.finished} finished the lap, ${count.crashed} left the road`;
  }

  // ---------- panels ----------
  const make = (tag, props = {}, ...children) => {
    const e = Object.assign(document.createElement(tag), props);
    e.append(...children);
    return e;
  };
  function row(colour, name, note, value, pressed, onclick) {
    const e = make("button", { type: "button", className: "row", onclick },
      make("i"), make("span", { textContent: name }), make("span", { textContent: note }), make("b", { textContent: value }));
    e.style.setProperty("--c", colour);
    e.setAttribute("aria-pressed", pressed);
    return e;
  }
  const endText = (car) => `finishes ${car.drives.filter((d) => d.end === "finished").length} of ${car.drives.length} tracks`;

  function drawPanels() {
    const evolution = isEvolution(), cars = carsOf(state.gen), car = cars[state.car];
    const best = bestIndex(cars), many = state.view === "best";
    $("intro").textContent = evolution
      ? `${D.stats.length} generations of ${D.generations[0].cars.length} cars. They start with random networks and only see through their camera. The best cars of each generation breed the next one.`
      : `One network learns by copying the automatic driver from 20,000 camera images. After every round of training it drives by itself, using only its camera.`;
    for (const [id, value] of [["source", state.source], ["view", state.view]]) {
      for (const b of $(id).children) b.setAttribute("aria-pressed", b.dataset.v === value);
    }
    $("view").children[0].hidden = !evolution;
    $("view").children[1].textContent = evolution ? "One car" : "One round";
    $("view").children[2].textContent = evolution ? "Best of every generation" : "All rounds together";
    $("genName").textContent = unit();
    $("picker").hidden = $("autoBox").hidden = many;
    $("autoBox").lastChild.textContent = ` Go to next ${unit().toLowerCase()} by itself`;
    $("cameraBox").hidden = state.view !== "one";
    if ($("gen").length !== genCount() || $("gen").dataset.source !== state.source) {
      $("gen").replaceChildren(...showcase().map((_, i) => make("option", { value: i, textContent: i })));
      $("gen").dataset.source = state.source;
    }
    $("gen").value = state.gen;
    $("prev").disabled = state.gen === 0;
    $("next").disabled = state.gen === genCount() - 1;
    const tracks = many || !evolution ? D.showcase.expert.drives : D.generations[state.gen].expert;
    $("track").replaceChildren(...tracks.map((d, i) =>
      make("option", { value: i, textContent: `${i + 1} (${d.direction === 1 ? "anticlockwise" : "clockwise"})` })));
    $("track").value = state.track;

    let facts;
    const family = [];
    if (state.view === "one") {
      const d = car.drives[state.track];
      facts = [["Score on this track", d.score.toFixed(0)], ["Average score", car.score.toFixed(0)],
        ["Distance", `${Math.max(d.distance, 0).toFixed(1)} m`], ["From centre", `${(d.center * 100).toFixed(1)} cm`]];
      facts.push(["Result", d.end === "finished" ? "Finished" : "Left road"]);
      if (car.parents.length) {
        family.push(car.parents.length === 1 ? "Survived unchanged from" : "Child of",
          ...car.parents.map((p) => make("button", {
            type: "button", textContent: `car ${p}, generation ${state.gen - 1}`,
            onclick: () => update({ gen: state.gen - 1, car: p, time: 0 }),
          })));
      } else if (evolution) family.push("First generation: random network, no parents");
    } else if (many) {
      const shown = [...state.shown].map((g) => showcase()[g].drives[state.track]);
      facts = [["Shown", shown.length], ["Finish this lap", shown.filter((d) => d.end === "finished").length]];
    } else {
      facts = [["Best score", cars[best].score.toFixed(0)],
        ["Average score", (cars.reduce((s, c) => s + c.score, 0) / cars.length).toFixed(0)],
        ["Finish this lap", `${cars.filter((c) => c.drives[state.track].end === "finished").length} of ${cars.length}`]];
    }
    $("facts").replaceChildren(...facts.map(([k, v]) => make("div", {}, make("dt", { textContent: k }), make("dd", { textContent: v }))));
    $("family").replaceChildren(...family);

    const list = [], tools = [];
    if (many) {
      $("listTitle").textContent = evolution ? "Show or hide generations, with average score" : "Show or hide rounds, with average score";
      const tool = (text, pick) => make("button", { type: "button", textContent: text, onclick: () => update({ shown: new Set([...showcase().keys()].filter(pick)) }) });
      tools.push(tool("All", () => true), tool("None", () => false), tool(evolution ? "Every 10th" : "Every 5th", defaultPick()),
        tool("First and last", (g) => g === 0 || g === genCount() - 1));
      showcase().forEach((entry, g) => list.push(row(genColour(g), `${unit()} ${g}`, endText(entry),
        entry.score.toFixed(0), state.shown.has(g), () => {
          const shown = new Set(state.shown);
          shown.delete(g) || shown.add(g);
          update({ shown }, true);
        })));
    } else if (evolution) {
      $("listTitle").textContent = `Cars of generation ${state.gen}, by average score`;
      cars.map((c, i) => [c, i]).sort((a, b) => b[0].score - a[0].score).forEach(([c, i]) =>
        list.push(row(i === best ? BEST : PALE, `Car ${i}`, endText(c), c.score.toFixed(0),
          state.view === "one" && i === state.car, () => update({ view: "one", car: i, time: state.view === "one" ? 0 : state.time }, true))));
    }
    $("listBox").hidden = !list.length;
    $("listTools").replaceChildren(...tools);
    const scroll = $("list").scrollTop;
    $("list").replaceChildren(...list);
    $("list").scrollTop = scroll;
  }
  const defaultPick = () => (g) => g % (isEvolution() ? 10 : 5) === 0 || g === genCount() - 1;

  // ---------- chart ----------
  const svg = (tag, attributes, text) => {
    const e = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [k, v] of Object.entries(attributes)) e.setAttribute(k, v);
    if (text !== undefined) e.textContent = text;
    return e;
  };
  function chartSeries() {
    if (isEvolution()) {
      return [
        { name: "Best car", colour: "var(--best)", values: D.stats.map((s) => s.best) },
        { name: "Average car", colour: "var(--mean)", values: D.stats.map((s) => s.mean) },
        { name: "Automatic driver", colour: "var(--soft)", dash: "5 5", values: D.stats.map((s) => s.expert) },
      ];
    }
    const training = D.showcase.training;
    return [
      { name: "Network", colour: "var(--best)", values: training.map((t) => t.score) },
      { name: "Automatic driver", colour: "var(--soft)", dash: "5 5", values: training.map(() => D.showcase.expert.score) },
    ];
  }

  function drawChart() {
    const box = $("chart"), width = box.clientWidth, height = 260;
    if (!width) return;
    const series = chartSeries(), n = series[0].values.length;
    const left = 34, right = width - 12, top = 12, bottom = height - 40;
    const low = Math.min(0, ...series.flatMap((s) => s.values));
    const X = (i) => left + ((right - left) * i) / Math.max(n - 1, 1);
    const Y = (v) => bottom - ((bottom - top) * (v - low)) / (100 - low);
    $("chartTitle").textContent = isEvolution() ? "Score of every generation" : "Score after every round of training";
    $("chartNote").textContent = `100 would be a perfect lap: the whole distance, always in the centre, without any steering movement. ${isEvolution()
      ? "Every generation drives on new tracks, so the lines go up and down a little." : "Round 0 is the untrained network."} Click the chart to open a ${unit().toLowerCase()}.`;
    const root = svg("svg", { viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": $("chartTitle").textContent });
    for (const v of [0, 25, 50, 75, 100]) {
      root.append(svg("line", { x1: left, x2: right, y1: Y(v), y2: Y(v), stroke: "var(--line)" }),
        svg("text", { x: left - 8, y: Y(v) + 5, "text-anchor": "end" }, v));
    }
    const every = n > 30 ? 10 : 5;
    for (let i = 0; i < n; i += every) root.append(svg("text", { x: X(i), y: bottom + 20, "text-anchor": "middle" }, i));
    root.append(svg("text", { x: right, y: height - 4, "text-anchor": "end" }, unit()));
    for (const s of series) {
      root.append(svg("polyline", { points: s.values.map((v, i) => `${X(i)},${Y(v)}`).join(" "), fill: "none",
        stroke: s.colour, "stroke-width": 2, "stroke-linejoin": "round", "stroke-dasharray": s.dash || "none" }));
    }
    $("legend").replaceChildren(...series.map((s) => {
      const e = make("span", { textContent: s.name });
      e.style.setProperty("--c", s.colour);
      if (s.dash) e.style.setProperty("--s", "dashed");
      return e;
    }));
    const cursor = svg("line", { y1: top, y2: bottom, stroke: "var(--ink)", "stroke-width": 1 });
    const dots = series.map((s) => svg("circle", { r: 4.5, fill: s.colour, stroke: "var(--bg)", "stroke-width": 2 }));
    root.append(cursor, ...dots);
    const tip = make("div", { id: "tip", hidden: true });
    const mark = (i) => {
      cursor.setAttribute("x1", X(i));
      cursor.setAttribute("x2", X(i));
      dots.forEach((d, k) => { d.setAttribute("cx", X(i)); d.setAttribute("cy", Y(series[k].values[i])); });
    };
    const at = (e) => {
      const x = e.clientX - box.getBoundingClientRect().left;
      return Math.min(n - 1, Math.max(0, Math.round(((x - left) / (right - left)) * (n - 1))));
    };
    root.addEventListener("pointermove", (e) => {
      const i = at(e);
      mark(i);
      tip.hidden = false;
      tip.textContent = `${unit()} ${i}: ${series.map((s) => `${s.name.toLowerCase()} ${s.values[i].toFixed(0)}`).join(", ")}`;
      tip.style.left = `${Math.max(0, Math.min(X(i) - tip.offsetWidth / 2, width - tip.offsetWidth))}px`;
    });
    root.addEventListener("pointerleave", () => { tip.hidden = true; mark(state.gen); });
    root.addEventListener("click", (e) => {
      const gen = at(e);
      update({ gen, car: bestIndex(carsOf(gen)), view: state.view === "best" ? (isEvolution() ? "all" : "one") : state.view, time: 0 });
    });
    mark(state.gen);
    box.replaceChildren(root, tip);

    const names = [unit(), ...series.map((s) => s.name)];
    const values = Array.from({ length: n }, (_, i) => [i, ...series.map((s) => s.values[i].toFixed(1))]);
    if (isEvolution()) {
      names.push("Laps finished");
      values.forEach((v, i) => v.push(`${D.stats[i].finished_runs} of ${D.stats[i].runs}`));
    } else {
      names.push("Steering error");
      values.forEach((v, i) => v.push(D.showcase.trainingError[i].toFixed(4)));
    }
    const line = (cells, tag) => make("tr", {}, ...cells.map((c) => make(tag, { textContent: c })));
    $("table").replaceChildren(make("thead", {}, line(names, "th")), make("tbody", {}, ...values.map((v) => line(v, "td"))));
  }

  // ---------- control ----------
  /** Change what is shown. Playback continues unless something else is asked for. */
  function update(change, keepTime = false) {
    const sourceChanged = change.source && change.source !== state.source;
    const viewChanged = change.view && change.view !== state.view;
    Object.assign(state, change);
    if (sourceChanged) {
      state.gen = 0; state.car = 0; state.time = 0;
      state.shown = new Set([...showcase().keys()].filter(defaultPick()));
      if (!isEvolution() && state.view === "all") state.view = "best";
    }
    if (viewChanged && !keepTime) state.time = 0;
    buildScene();
    drawPanels();
    if (sourceChanged || change.gen !== undefined) drawChart();
    drawFrame();
  }
  function setPlaying(playing) {
    if (playing && state.time >= scene.duration) state.time = 0;
    state.playing = playing;
    $("play").textContent = playing ? "Pause" : "Play";
  }
  const goTo = (gen) => {
    if (gen >= 0 && gen < genCount()) update({ gen, time: 0, car: state.view === "one" ? bestIndex(carsOf(gen)) : 0 });
  };

  let last = 0, heldSince = 0;
  function tick(now) {
    const passed = Math.min((now - last) / 1000, 0.1);
    last = now;
    if (state.playing) {
      if (state.time < scene.duration) {
        state.time = Math.min(state.time + passed * state.speed, scene.duration);
        heldSince = now;
        drawFrame();
      } else if (state.auto && state.view !== "best" && state.gen < genCount() - 1) {
        if (now - heldSince > 800) goTo(state.gen + 1);
      } else setPlaying(false);
    }
    requestAnimationFrame(tick);
  }

  function connect() {
    for (const id of ["source", "view"]) {
      $(id).addEventListener("click", (e) => {
        const value = e.target.dataset.v;
        if (!value) return;
        const change = { [id]: value };
        if (value === "one" && state.view !== "one") change.car = bestIndex(carsOf(state.gen));
        update(change);
      });
    }
    $("play").onclick = () => setPlaying(!state.playing);
    $("restart").onclick = () => { state.time = 0; setPlaying(true); drawFrame(); };
    $("time").oninput = (e) => { state.time = (e.target.value / 1000) * scene.duration; drawFrame(); };
    $("gen").onchange = (e) => goTo(Number(e.target.value));
    $("prev").onclick = () => goTo(state.gen - 1);
    $("next").onclick = () => goTo(state.gen + 1);
    $("track").onchange = (e) => update({ track: Number(e.target.value), time: 0 });
    $("speed").onchange = (e) => { state.speed = Number(e.target.value); };
    $("ghost").onchange = (e) => update({ ghost: e.target.checked });
    $("auto").onchange = (e) => { state.auto = e.target.checked; };
    map.onclick = (e) => { // open the car nearest to the click
      if (state.view !== "all") return;
      const box = map.getBoundingClientRect();
      const x = view.x + ((e.clientX - box.left) / box.width - 0.5) * view.size;
      const y = view.y + (0.5 - (e.clientY - box.top) / box.height) * view.size;
      let nearest = null, best = 0.4;
      for (const { drive, car } of scene.drives) {
        if (car === undefined) continue;
        const p = poseAt(drive, state.time), d = Math.hypot(p.x - x, p.y - y);
        if (d < best) { best = d; nearest = car; }
      }
      if (nearest !== null) update({ view: "one", car: nearest }, true);
    };
    document.addEventListener("keydown", (e) => {
      if (/^(INPUT|SELECT|BUTTON|SUMMARY)$/.test(e.target.tagName)) return;
      if (e.key === " ") { e.preventDefault(); setPlaying(!state.playing); }
      if (e.key === "ArrowLeft") goTo(state.gen - 1);
      if (e.key === "ArrowRight") goTo(state.gen + 1);
    });
    const resize = new ResizeObserver(() => {
      const size = Math.round(Math.min(map.clientWidth * (window.devicePixelRatio || 1), 1400));
      if (size && size !== map.width) { map.width = map.height = size; }
      drawChart();
      drawFrame();
    });
    resize.observe($("app"));
  }

  async function start() {
    if (typeof REPLAY_META === "undefined") throw new Error("data.js is missing. Build the page with tools.build_replay.");
    if (typeof DecompressionStream === "undefined") throw new Error("This browser is too old to open the recorded drives.");
    D = JSON.parse(new TextDecoder().decode(await unzip(REPLAY_META)));
    steps = new Int8Array(await unzip(REPLAY_STEPS));
    stepCount = steps.length / 4;
    state.shown = new Set([...showcase().keys()].filter(defaultPick()));
    $("origin").textContent = `Recorded runs: ${D.runs.join(" and ")}. The page only plays back what the Python simulator saved.`;
    map.width = map.height = 800;
    update({});
    connect();
    $("app").removeAttribute("aria-busy");
    setPlaying(!matchMedia("(prefers-reduced-motion: reduce)").matches);
    requestAnimationFrame((now) => { last = now; tick(now); });
    window.replay = { state, poseAt, data: D, update, setPlaying, pathOf }; // for the browser check
  }
  start().catch((error) => { $("status").textContent = error.message; });
}
