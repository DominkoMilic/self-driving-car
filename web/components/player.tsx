"use client";

import dynamic from "next/dynamic";
import { useEffect, useMemo, useReducer, useState, type Dispatch } from "react";
import {
  bestIndex, buildScene, carsOf, entriesOf, entryName, initialState, numberOf, parkingOf, reducer,
  type Action, type Scene, type Selection, type Source, type View,
} from "@/lib/player.ts";
import type { Layers } from "@/lib/obstacles.ts";
import type { Replay } from "@/lib/replay.ts";
import type { Drive, ObstacleDrive, ParkingMeta, Way } from "@/lib/types.ts";
import { CameraView } from "./camera-view";
import { EntryList } from "./entry-list";
import { ParkingAid } from "./parking-aid";
import { ScoreChart } from "./score-chart";
import { TrackMap } from "./track-map";
import { Transport } from "./transport";
import { usePlayback } from "./use-playback";
import { Band, Button, Checkbox, Choice, Facts, Note, Select, Title } from "./ui";

/** Loaded only when it is opened, because the 3D library is large. */
export const Track3d = dynamic(() => import("./track-3d").then((m) => m.Track3d), {
  ssr: false,
  loading: () => <div className="aspect-square w-full rounded bg-[#050608]" />,
});

export type Display = "top" | "3d";
export const DISPLAYS: { value: Display; label: string }[] = [
  { value: "top", label: "Top view" },
  { value: "3d", label: "3D" },
];
const SOURCES: { value: Source; label: string }[] = [
  { value: "evolution", label: "Evolution" },
  { value: "training", label: "Copying a good driver" },
  { value: "obstacles", label: "Avoiding obstacles" },
  { value: "parking", label: "Parking" },
];
export const GENERATION_VIEWS: { value: View; label: string }[] = [
  { value: "all", label: "All cars" },
  { value: "one", label: "One car" },
  { value: "best", label: "Best of every generation" },
];
const VIEWS: Record<Source, { value: View; label: string }[]> = {
  evolution: GENERATION_VIEWS,
  parking: GENERATION_VIEWS,
  training: [
    { value: "one", label: "One round" },
    { value: "best", label: "All rounds together" },
  ],
  obstacles: [
    { value: "one", label: "One setup" },
    { value: "best", label: "All setups together" },
  ],
};
const UNITS: Record<Source, string> = { evolution: "Generation", training: "Round", obstacles: "Setup", parking: "Generation" };
const WAY_NAMES: Record<Way | "any", string> = { any: "Any way", forwards: "Forwards", backwards: "Backwards", sideways: "Sideways" };
const ENDS: Record<string, string> = {
  finished: "Finished the lap",
  stopped: "Stopped before the obstacle on the road",
  "needless stop": "Stopped for an obstacle beside the road, although the way was free",
  hit: "Hit an obstacle",
  parked: "Parked",
  "not parked": "Not parked in time, or stopped in the wrong place",
  "left the lot": "Drove away from the space",
};
const endText = (drive: Drive) => (drive.end === "hit" && typeof drive.track === "string" ? "Hit a parked car" : ENDS[drive.end]) ?? "Left the road";

export function Player({ replay }: { replay: Replay }) {
  const [state, dispatch] = useReducer(reducer, replay, initialState);
  const [display, setDisplay] = useState<Display>("top");
  const Track = display === "3d" ? Track3d : TrackMap;
  const { selection, time, playing } = state;
  const { source, view, gen, car, track } = selection;
  const scene = useMemo(() => buildScene(replay, selection), [replay, selection]);
  const [layers, setLayers] = useState<Layers>({ obstacles: true, rays: false, levels: true });
  const unit = UNITS[source];
  const chosen = carsOf(replay, selection, gen)[car].drives[track];

  useEffect(() => {
    if (!matchMedia("(prefers-reduced-motion: reduce)").matches) dispatch({ type: "play", playing: true });
  }, []);

  usePlayback(playing, dispatch);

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

  const around = source === "obstacles" && selection.view === "one" && replay.obstacles!.meta.setups[gen].id === "around";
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
              ? around
                ? "Three obstacles stand on the road, with enough room beside each. A small network finds the road in the camera image, and the 12 sensors measure how wide the gaps are. The car slows down, drives around the obstacle on the better side, and returns to the middle. Without enough room, it would stop."
                : "The finished network drives one lap. Obstacles beside the road must be passed, and one stands on the road, where the car must stop. The network only steers. Stopping is the job of the safety layer, which uses the distance sensors. Backwards, the automatic driver steers, because the camera only looks ahead."
              : source === "parking"
              ? parkingText(parkingOf(replay, selection))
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
            {source === "parking" && replay.parking.length > 1 && (
              <Choice
                label="Way of parking"
                options={replay.parking.map(({ meta }) => ({ value: meta.way, label: WAY_NAMES[meta.way] }))}
                value={parkingOf(replay, selection).way}
                onChange={(value) =>
                  dispatch({ type: "select", change: { way: replay.parking.findIndex(({ meta }) => meta.way === value) } })}
              />
            )}
            {scene.levels && (
              <div className="flex flex-wrap gap-x-5">
                <Checkbox
                  label="Distance levels"
                  checked={layers.levels}
                  onChange={(levels) => setLayers({ ...layers, levels })}
                />
                {source === "obstacles" && (
                  <>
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
                  </>
                )}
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
              {view === "one" && replay.aidOf(chosen) && layers.levels && (
                <ParkingAid replay={replay} drive={chosen} time={time} />
              )}
              {view === "one" && source !== "parking" && (
                <CameraView
                  replay={replay}
                  drive={chosen}
                  time={time}
                  obstacles={layers.obstacles}
                />
              )}
              <Details replay={replay} selection={selection} dispatch={dispatch} />
              <EntryList replay={replay} selection={selection} dispatch={dispatch} />
            </aside>
          </div>
          {source === "parking" && <TestResult test={parkingOf(replay, selection).test} />}
          {source === "obstacles" ? (
            <Note>
              Distance levels work like the parking aid of a real car. Each of the 12 sensors shows the
              free space between the body of the car and the nearest thing it sees. Level 1 starts at{" "}
              {replay.obstacles!.meta.aid.limits.map((l) => Math.round(l * 100)).join(", then ")} cm for
              level 5. The newest level blinks, and blinks faster when closer. They only inform: the
              safety layer decides about stopping. Only the setup Going around steers past obstacles on the
              road. In the other setups the car must stop. Sensor rays show the raw measurements: blue means
              nothing within 2 m, and yellow to red means something is near.
            </Note>
          ) : (
            <ScoreChart replay={replay} selection={selection} dispatch={dispatch} />
          )}
          <Note>
            Recorded runs: {[...replay.meta.runs, replay.obstacles?.meta.run, ...replay.parking.map((p) => p.meta.run)].filter(Boolean).join(", ")}. The page only plays back what the Python
            simulator saved.
          </Note>
        </Band>
      </main>
    </>
  );
}

const WAY_TEXTS: Record<Way | "any", string> = {
  any: "park",
  forwards: "drive forwards into the green space",
  backwards: "drive backwards into the green space",
  sideways: "park sideways in the green space between two cars",
};

function parkingText({ way, numbers, population }: ParkingMeta): string {
  return `${numbers.at(-1)! + 1} generations of ${population} cars learn to ${WAY_TEXTS[way]}. They control steering and speed, and only know the 12 distance sensors and the place of the green space, not the camera image. Nobody shows them how to park: they only get a score for where they end up.${way === "forwards" ? "" : " Driving past the space first counts as getting closer."} Every car drives alone.`;
}

/** The test in lots that nobody used before. */
function TestResult({ test }: Pick<ParkingMeta, "test">) {
  if (!test) return null;
  const { lots, first, chosen } = test;
  return (
    <div id="test" className="mb-6">
      <Title>Test in {lots} new parking lots</Title>
      <Facts facts={[["Finished car parks in", `${chosen} of ${lots}`], ["Best car of generation 0", `${first} of ${lots}`]]} />
      <Note>These lots were used only once, after the evolution was finished.</Note>
    </div>
  );
}

export function Status({ replay, scene, time, view }: { replay: Replay; scene: Scene; time: number; view: View }) {
  const count = { driving: 0, finished: 0, stopped: 0, hit: 0, crashed: 0, parked: 0, missed: 0 };
  let one = "";
  let withObstacles = false;
  const parking = replay.lotOf(scene.track) !== undefined;
  for (const { drive, ghost } of scene.items) {
    if (ghost) continue;
    withObstacles ||= replay.setupOf(drive) !== undefined;
    const driving = time < replay.duration(drive) - 1e-6;
    one = driving ? "Driving" : endText(drive);
    if (driving) count.driving++;
    else if (drive.end === "finished") count.finished++;
    else if (drive.end === "stopped" || drive.end === "needless stop") count.stopped++;
    else if (drive.end === "hit") count.hit++;
    else if (drive.end === "parked") count.parked++;
    else if (parking) count.missed++;
    else count.crashed++;
  }
  const many = parking
    ? `${count.driving} driving, ${count.parked} parked, ${count.hit} hit something, ${count.missed} did not park`
    : withObstacles
    ? `${count.driving} driving, ${count.stopped} stopped, ${count.hit} hit an obstacle`
    : `${count.driving} driving, ${count.finished} finished the lap, ${count.crashed} left the road`;
  return (
    <p id="status" className="min-h-9 pt-2 font-medium">
      {view === "one" ? one : many}
    </p>
  );
}

type PanelProps = { replay: Replay; selection: Selection; dispatch: Dispatch<Action> };

export function Picker({ replay, selection, unit, dispatch }: PanelProps & { unit: string }) {
  const { source, gen } = selection;
  const count = entriesOf(replay, selection).length;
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
            {source === "obstacles" ? entryName(replay, selection, g) : numberOf(replay, selection, g)}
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
    const entries = entriesOf(replay, selection);
    if (view === "best") {
      return (
        <dl className="flex flex-col gap-2">
          {selection.shown.map((g) => (
            <div key={g}>
              <dt className="text-sm text-soft">{entryName(replay, selection, g)}</dt>
              <dd className="font-semibold">{endText(entries[g].drives[track])}</dd>
            </div>
          ))}
        </dl>
      );
    }
    const drive = entries[gen].drives[track] as ObstacleDrive;
    const setup = replay.obstacles!.meta.setups[gen].id;
    return (
      <>
        <Facts
          facts={[
            ["Driven", `${drive.distance.toFixed(1)} m`],
            [setup === "around" ? "Nearest to an obstacle" : "Free space at the end", `${(drive.gap * 100).toFixed(0)} cm`],
            setup === "around"
              ? ["Finished laps", `${entries[gen].drives.filter((d) => d.end === "finished").length} of ${entries[gen].drives.length}`]
              : ["Correct stops", `${entries[gen].drives.filter((d) => d.end === "stopped").length} of ${entries[gen].drives.length}`],
          ]}
        />
        <p className="font-medium">On this track: {endText(drive)}</p>
      </>
    );
  }
  const [goal, goalText] = source === "parking" ? ["parked", "Park in this lot"] : ["finished", "Finish this lap"];
  if (view === "best") {
    const entries = entriesOf(replay, selection);
    const drives = selection.shown.map((g) => entries[g].drives[track]);
    const good = drives.filter((d) => d.end === goal).length;
    return <Facts facts={[["Shown", drives.length], [goalText, good]]} />;
  }
  const cars = carsOf(replay, selection, gen);
  if (view === "all") {
    const mean = cars.reduce((sum, c) => sum + c.score, 0) / cars.length;
    const good = cars.filter((c) => c.drives[track].end === goal).length;
    return (
      <Facts
        facts={[
          ["Best score", cars[bestIndex(cars)].score.toFixed(0)],
          ["Average score", mean.toFixed(0)],
          [goalText, `${good} of ${cars.length}`],
        ]}
      />
    );
  }
  const { score, parents, drives } = cars[selection.car];
  const drive = drives[track];
  if (source === "parking") {
    return (
      <>
        <Facts
          facts={[
            ["Score in this lot", drive.score.toFixed(0)],
            ["Time", `${replay.duration(drive).toFixed(1)} s`],
            ["Away from its goal", `${(drive.distance * 100).toFixed(1)} cm`],
          ]}
        />
        <p className="font-medium">In this lot: {endText(drive)}</p>
      </>
    );
  }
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
