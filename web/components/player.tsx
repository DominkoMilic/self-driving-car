"use client";

import dynamic from "next/dynamic";
import { useEffect, useMemo, useReducer, useState, type Dispatch } from "react";
import {
  bestIndex, buildScene, carsOf, entriesOf, entryName, initialState, reducer,
  type Action, type Scene, type Selection, type Source, type View,
} from "@/lib/player.ts";
import type { Layers } from "@/lib/obstacles.ts";
import type { Replay } from "@/lib/replay.ts";
import type { Drive, ObstacleDrive } from "@/lib/types.ts";
import { CameraView } from "./camera-view";
import { EntryList } from "./entry-list";
import { ParkingAid } from "./parking-aid";
import { ScoreChart } from "./score-chart";
import { TrackMap } from "./track-map";
import { Transport } from "./transport";
import { Band, Button, Checkbox, Choice, Facts, Note, Select } from "./ui";

/** Loaded only when it is opened, because the 3D library is large. */
const Track3d = dynamic(() => import("./track-3d").then((m) => m.Track3d), {
  ssr: false,
  loading: () => <div className="aspect-square w-full rounded bg-[#050608]" />,
});

type Display = "top" | "3d";
const DISPLAYS: { value: Display; label: string }[] = [
  { value: "top", label: "Top view" },
  { value: "3d", label: "3D" },
];
const SOURCES: { value: Source; label: string }[] = [
  { value: "evolution", label: "Evolution" },
  { value: "training", label: "Copying a good driver" },
  { value: "obstacles", label: "Avoiding obstacles" },
];
const VIEWS: Record<Source, { value: View; label: string }[]> = {
  evolution: [
    { value: "all", label: "All cars" },
    { value: "one", label: "One car" },
    { value: "best", label: "Best of every generation" },
  ],
  training: [
    { value: "one", label: "One round" },
    { value: "best", label: "All rounds together" },
  ],
  obstacles: [
    { value: "one", label: "One setup" },
    { value: "best", label: "All setups together" },
  ],
};
const UNITS: Record<Source, string> = { evolution: "Generation", training: "Round", obstacles: "Setup" };
const ENDS: Record<string, string> = {
  finished: "Finished the lap",
  stopped: "Stopped before the obstacle on the road",
  "needless stop": "Stopped for an obstacle beside the road, although the way was free",
  hit: "Hit an obstacle",
};
const endText = (drive: Drive) => ENDS[drive.end] ?? "Left the road";

/** Longest step of the playback, so that it does not jump after the tab was hidden. */
const MAX_STEP_S = 0.1;

export function Player({ replay }: { replay: Replay }) {
  const [state, dispatch] = useReducer(reducer, replay, initialState);
  const [display, setDisplay] = useState<Display>("top");
  const Track = display === "3d" ? Track3d : TrackMap;
  const { selection, time, playing } = state;
  const { source, view, gen, car, track } = selection;
  const scene = useMemo(() => buildScene(replay, selection), [replay, selection]);
  const [layers, setLayers] = useState<Layers>({ obstacles: true, rays: false, levels: true });
  const unit = UNITS[source];

  useEffect(() => {
    if (!matchMedia("(prefers-reduced-motion: reduce)").matches) dispatch({ type: "play", playing: true });
  }, []);

  useEffect(() => {
    if (!playing) return;
    let last = performance.now();
    let frame = requestAnimationFrame(function step(now) {
      dispatch({ type: "tick", seconds: Math.min(Math.max(now - last, 0) / 1000, MAX_STEP_S) });
      last = now;
      frame = requestAnimationFrame(step);
    });
    return () => cancelAnimationFrame(frame);
  }, [playing]);

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if ((event.target as Element).closest("input, select, button, summary")) return;
      if (event.key === " ") {
        event.preventDefault();
        dispatch({ type: "play", playing: !playing });
      }
      if (event.key === "ArrowLeft") dispatch({ type: "go", gen: gen - 1 });
      if (event.key === "ArrowRight") dispatch({ type: "go", gen: gen + 1 });
    };
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, [playing, gen]);

  const openCar = (index: number) =>
    dispatch({ type: "select", change: { view: "one", car: index }, keepTime: true });

  return (
    <>
      <header className="bg-band text-on-band">
        <Band>
          <div className="flex flex-wrap items-center gap-x-6 gap-y-2.5">
            <h1 className="flex-[1_1_300px] font-title text-4xl leading-none font-bold sm:text-5xl">
              Cars learning to drive
            </h1>
            <Choice
              label="Way of learning"
              options={SOURCES}
              value={source}
              onBand
              onChange={(value) => dispatch({ type: "select", change: { source: value } })}
            />
          </div>
          <p className="mt-2.5 max-w-[75ch]">
            {source === "obstacles"
              ? "The finished network drives one lap. Obstacles beside the road must be passed, and one stands on the road, where the car must stop. The network only steers. Stopping is the job of the safety layer, which uses the distance sensors. Backwards, the automatic driver steers, because the camera only looks ahead."
              : source === "evolution"
              ? `${replay.meta.stats.length} generations of ${replay.meta.generations[0].cars.length} cars. Generation 0 has random networks, so nearly all of its cars leave the road and only a few get lucky. The best cars of each generation breed the next one. They only see through their camera.`
              : "One network learns by copying the automatic driver from 20,000 camera images. After every round of training it drives by itself, using only its camera."}
          </p>
        </Band>
      </header>
      <main>
        <Band>
          <div className="flex flex-wrap gap-x-6 gap-y-2.5">
            <Choice
              label="View"
              options={VIEWS[source]}
              value={view}
              onChange={(value) => dispatch({ type: "select", change: { view: value } })}
            />
            <Choice label="Display" options={DISPLAYS} value={display} onChange={setDisplay} />
            {source === "obstacles" && (
              <div className="flex flex-wrap gap-x-5">
                <Checkbox
                  label="Distance levels"
                  checked={layers.levels}
                  onChange={(levels) => setLayers({ ...layers, levels })}
                />
                <Checkbox
                  label="Sensor rays"
                  checked={layers.rays}
                  onChange={(rays) => setLayers({ ...layers, rays })}
                />
                <Checkbox
                  label="Obstacles"
                  checked={layers.obstacles}
                  onChange={(obstacles) => setLayers({ ...layers, obstacles })}
                />
              </div>
            )}
          </div>
          <div className="mt-3.5 mb-8 grid grid-cols-1 gap-5 md:grid-cols-[minmax(0,1.45fr)_minmax(0,1fr)]">
            <div className="min-w-0">
              <Track
                replay={replay}
                scene={scene}
                time={time}
                layers={layers}
                onCar={view === "all" ? openCar : undefined}
              />
              <Status replay={replay} scene={scene} time={time} view={view} />
              <Transport state={state} duration={scene.duration} unit={unit} dispatch={dispatch} />
            </div>
            <aside className="flex min-w-0 flex-col gap-3.5">
              {view !== "best" && <Picker replay={replay} selection={selection} unit={unit} dispatch={dispatch} />}
              {source === "obstacles" && view === "one" && layers.levels && (
                <ParkingAid replay={replay} drive={entriesOf(replay, source)[gen].drives[track]} time={time} />
              )}
              {view === "one" && (
                <CameraView
                  replay={replay}
                  drive={carsOf(replay, source, gen)[car].drives[track]}
                  time={time}
                  obstacles={layers.obstacles}
                />
              )}
              <Details replay={replay} selection={selection} dispatch={dispatch} />
              <EntryList replay={replay} selection={selection} dispatch={dispatch} />
            </aside>
          </div>
          {source === "obstacles" ? (
            <Note>
              Distance levels work like the parking aid of a real car. Each of the 12 sensors shows the
              free space between the body of the car and the nearest thing it sees. Level 1 starts at{" "}
              {replay.obstacles!.meta.aid.limits.map((l) => Math.round(l * 100)).join(", then ")} cm for
              level 5. The newest level blinks, and blinks faster when closer. They only inform: the
              safety layer decides about stopping. Sensor rays show the raw measurements: blue means
              nothing within 2 m, and yellow to red means something is near.
            </Note>
          ) : (
            <ScoreChart replay={replay} source={source} gen={gen} dispatch={dispatch} />
          )}
          <Note>
            Recorded runs: {[...replay.meta.runs, replay.obstacles?.meta.run].filter(Boolean).join(", ")}. The page only plays back what the Python
            simulator saved.
          </Note>
        </Band>
      </main>
    </>
  );
}

function Status({ replay, scene, time, view }: { replay: Replay; scene: Scene; time: number; view: View }) {
  const count = { driving: 0, finished: 0, stopped: 0, hit: 0, crashed: 0 };
  let one = "";
  let withObstacles = false;
  for (const { drive, ghost } of scene.items) {
    if (ghost) continue;
    withObstacles ||= replay.setupOf(drive) !== undefined;
    const driving = time < replay.duration(drive) - 1e-6;
    one = driving ? "Driving" : endText(drive);
    if (driving) count.driving++;
    else if (drive.end === "finished") count.finished++;
    else if (drive.end === "stopped" || drive.end === "needless stop") count.stopped++;
    else if (drive.end === "hit") count.hit++;
    else count.crashed++;
  }
  const many = withObstacles
    ? `${count.driving} driving, ${count.stopped} stopped, ${count.hit} hit an obstacle`
    : `${count.driving} driving, ${count.finished} finished the lap, ${count.crashed} left the road`;
  return (
    <p id="status" className="min-h-9 pt-2 font-medium">
      {view === "one" ? one : many}
    </p>
  );
}

type PanelProps = { replay: Replay; selection: Selection; dispatch: Dispatch<Action> };

function Picker({ replay, selection, unit, dispatch }: PanelProps & { unit: string }) {
  const { source, gen } = selection;
  const count = entriesOf(replay, source).length;
  const go = (to: number) => dispatch({ type: "go", gen: to });
  const name = unit.toLowerCase();
  return (
    <div className="flex items-center justify-between font-semibold">
      <Button id="prev" className="w-12" aria-label={`Previous ${name}`} disabled={gen === 0} onClick={() => go(gen - 1)}>
        &#8249;
      </Button>
      <Select id="gen" label={unit} value={gen} onChange={(e) => go(Number(e.target.value))}>
        {[...Array(count).keys()].map((g) => (
          <option key={g} value={g}>
            {source === "obstacles" ? entryName(replay, source, g) : g}
          </option>
        ))}
      </Select>
      <Button id="next" className="w-12" aria-label={`Next ${name}`} disabled={gen === count - 1} onClick={() => go(gen + 1)}>
        &#8250;
      </Button>
    </div>
  );
}

function Details({ replay, selection, dispatch }: PanelProps) {
  const { source, view, gen, track } = selection;
  if (source === "obstacles") {
    const entries = entriesOf(replay, source);
    if (view === "best") {
      return (
        <dl className="flex flex-col gap-2">
          {selection.shown.map((g) => (
            <div key={g}>
              <dt className="text-sm text-soft">{entryName(replay, source, g)}</dt>
              <dd className="font-semibold">{endText(entries[g].drives[track])}</dd>
            </div>
          ))}
        </dl>
      );
    }
    const drive = entries[gen].drives[track] as ObstacleDrive;
    return (
      <>
        <Facts
          facts={[
            ["Driven", `${drive.distance.toFixed(1)} m`],
            ["Free space at the end", `${(drive.gap * 100).toFixed(0)} cm`],
            ["Correct stops", `${entries[gen].drives.filter((d) => d.end === "stopped").length} of ${entries[gen].drives.length}`],
          ]}
        />
        <p className="font-medium">On this track: {endText(drive)}</p>
      </>
    );
  }
  if (view === "best") {
    const entries = entriesOf(replay, source);
    const drives = selection.shown.map((g) => entries[g].drives[track]);
    const finished = drives.filter((d) => d.end === "finished").length;
    return <Facts facts={[["Shown", drives.length], ["Finish this lap", finished]]} />;
  }
  const cars = carsOf(replay, source, gen);
  if (view === "all") {
    const mean = cars.reduce((sum, c) => sum + c.score, 0) / cars.length;
    const finished = cars.filter((c) => c.drives[track].end === "finished").length;
    return (
      <Facts
        facts={[
          ["Best score", cars[bestIndex(cars)].score.toFixed(0)],
          ["Average score", mean.toFixed(0)],
          ["Finish this lap", `${finished} of ${cars.length}`],
        ]}
      />
    );
  }
  const { score, parents, drives } = cars[selection.car];
  const drive = drives[track];
  return (
    <>
      <Facts
        facts={[
          ["Score on this track", drive.score.toFixed(0)],
          ["Average score", score.toFixed(0)],
          ["Distance", `${Math.max(drive.distance, 0).toFixed(1)} m`],
          ["From centre", `${(drive.center * 100).toFixed(1)} cm`],
          ["Result", drive.end === "finished" ? "Finished" : "Left road"],
        ]}
      />
      {source === "evolution" && (
        <div id="family" className="flex flex-wrap items-center gap-2">
          {parents.length === 0 && "First generation: random network, no parents"}
          {parents.length === 1 && "Survived unchanged from"}
          {parents.length === 2 && "Child of"}
          {parents.map((parent, i) => (
            <Button
              key={i}
              onClick={() => dispatch({ type: "select", change: { gen: gen - 1, car: parent } })}
            >
              car {parent}, generation {gen - 1}
            </Button>
          ))}
        </div>
      )}
    </>
  );
}
