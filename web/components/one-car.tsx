"use client";

import { useEffect, useMemo, useReducer, useState } from "react";
import { buildScene, carsOf, parkingState, reducer, type PlayerState } from "@/lib/player.ts";
import { loadRun, type Replay } from "@/lib/replay.ts";
import { ParkingAid } from "./parking-aid";
import { DISPLAYS, Status, Track3d, type Display } from "./player";
import { TrackMap } from "./track-map";
import { Transport } from "./transport";
import { Checkbox, Choice, Title } from "./ui";
import { usePlayback } from "./use-playback";

const LAYERS = { obstacles: true, rays: false, levels: true };
const WAIT_MS = 1200;

/** The finished car in one lot after another. `run` is a file in public/history/. */
export function OneCar({ run }: { run: string }) {
  const [replay, setReplay] = useState<Replay | null>(null);
  const [error, setError] = useState("");
  useEffect(() => {
    let mounted = true;
    loadRun(run).then(
      (loaded) => mounted && setReplay(loaded),
      (reason: Error) => mounted && setError(reason.message),
    );
    return () => {
      mounted = false;
    };
  }, [run]);
  if (replay) return <Viewer replay={replay} />;
  return <p role="status" className="min-h-120 py-5">{error || "Loading the drives"}</p>;
}

const start = (replay: Replay): PlayerState =>
  reducer(parkingState(replay), { type: "select", change: { view: "one" } });

function Viewer({ replay }: { replay: Replay }) {
  const [state, dispatch] = useReducer(reducer, replay, start);
  const [display, setDisplay] = useState<Display>("3d");
  const [next, setNext] = useState(true);
  const Track = display === "3d" ? Track3d : TrackMap;
  const { selection, time, playing } = state;
  const scene = useMemo(() => buildScene(replay, selection), [replay, selection]);
  const { drives } = carsOf(replay, selection, 0)[0];
  const { track } = selection;
  const over = time >= scene.duration - 1e-6;
  usePlayback(playing, dispatch);

  useEffect(() => {
    if (!matchMedia("(prefers-reduced-motion: reduce)").matches) dispatch({ type: "play", playing: true });
  }, []);

  useEffect(() => {
    if (!over || !next) return;
    const timer = setTimeout(() => {
      dispatch({ type: "select", change: { track: (track + 1) % drives.length } });
      dispatch({ type: "play", playing: true });
    }, WAIT_MS);
    return () => clearTimeout(timer);
  }, [over, next, track, drives.length]);

  return (
    <>
      <div className="flex flex-wrap gap-x-6 gap-y-2.5">
        <Choice label="Display" options={DISPLAYS} value={display} onChange={setDisplay} />
        <Checkbox label="Go to the next lot by itself" checked={next} onChange={setNext} />
      </div>
      <div className="mt-3.5 grid grid-cols-1 gap-5 md:grid-cols-[minmax(0,1.45fr)_minmax(0,1fr)]">
        <div className="min-w-0">
          <Track replay={replay} scene={scene} time={time} layers={LAYERS} />
          <Status replay={replay} scene={scene} time={time} view="one" />
          <Transport state={state} duration={scene.duration} dispatch={dispatch} />
        </div>
        <aside className="flex min-w-0 flex-col gap-3.5">
          <ParkingAid replay={replay} drive={drives[track]} time={time} />
          <div>
            <Title>Choose a lot</Title>
            <div id="lots" className="mt-2 border-t border-line">
              {drives.map((drive, i) => {
                const lot = replay.lotOf(drive.track)!;
                return (
                  <button
                    key={drive.track}
                    type="button"
                    aria-pressed={i === track}
                    onClick={() => {
                      dispatch({ type: "select", change: { track: i } });
                      dispatch({ type: "play", playing: true });
                    }}
                    className="flex min-h-11 w-full items-center justify-between gap-4 border-b border-line px-2 text-left hover:bg-panel aria-pressed:bg-panel aria-pressed:font-semibold"
                  >
                    <span>{SPACES[lot.kind] ?? lot.kind}</span>
                    <span className="text-sm text-soft">parks {lot.way}</span>
                  </button>
                );
              })}
            </div>
          </div>
        </aside>
      </div>
    </>
  );
}

const SPACES: Record<string, string> = {
  "right angle": "Right angle",
  slanted: "Slanted",
  beside: "Beside the lane",
};
