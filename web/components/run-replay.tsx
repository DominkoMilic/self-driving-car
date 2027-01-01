"use client";

import { useEffect, useMemo, useReducer, useState } from "react";
import { buildScene, carsOf, parkingState, reducer } from "@/lib/player.ts";
import { loadRun, type Replay } from "@/lib/replay.ts";
import { EntryList } from "./entry-list";
import { ParkingAid } from "./parking-aid";
import { DISPLAYS, GENERATION_VIEWS, Picker, Status, Track3d, type Display } from "./player";
import { TrackMap } from "./track-map";
import { Transport } from "./transport";
import { Button, Choice, Note } from "./ui";
import { usePlayback } from "./use-playback";

/** Some generations of one evolution. Loaded when it is asked for, to keep the page light. */
export function RunReplay({ id }: { id: string }) {
  const [wanted, setWanted] = useState(false);
  const [replay, setReplay] = useState<Replay | null>(null);
  const [error, setError] = useState("");

  useEffect(() => {
    if (!wanted) return;
    let mounted = true;
    loadRun(id).then(
      (loaded) => mounted && setReplay(loaded),
      (reason: Error) => mounted && setError(reason.message),
    );
    return () => {
      mounted = false;
    };
  }, [id, wanted]);

  if (replay) return <Viewer replay={replay} />;
  return (
    <div className="my-3">
      <Button strong disabled={wanted && !error} onClick={() => setWanted(true)}>
        {wanted && !error ? "Loading the drives" : "Load the drives"}
      </Button>
      {error && <p role="status" className="mt-2">{error}</p>}
    </div>
  );
}

const LAYERS = { obstacles: false, rays: false, levels: true };

function Viewer({ replay }: { replay: Replay }) {
  const [state, dispatch] = useReducer(reducer, replay, parkingState);
  const [display, setDisplay] = useState<Display>("top");
  const Track = display === "3d" ? Track3d : TrackMap;
  const { selection, time, playing } = state;
  const { view, gen, car, track } = selection;
  const scene = useMemo(() => buildScene(replay, selection), [replay, selection]);
  usePlayback(playing, dispatch);
  const chosen = carsOf(replay, selection, gen)[car].drives[track];
  const openCar = (index: number) =>
    dispatch({ type: "select", change: { view: "one", car: index }, keepTime: true });

  return (
    <div className="mt-3">
      <div className="flex flex-wrap gap-x-6 gap-y-2.5">
        <Choice
          label="View"
          options={GENERATION_VIEWS}
          value={view}
          onChange={(value) => dispatch({ type: "select", change: { view: value } })}
        />
        <Choice label="Display" options={DISPLAYS} value={display} onChange={setDisplay} />
      </div>
      <div className="mt-3.5 grid grid-cols-1 gap-5 md:grid-cols-[minmax(0,1.45fr)_minmax(0,1fr)]">
        <div className="min-w-0">
          <Track
            replay={replay}
            scene={scene}
            time={time}
            layers={LAYERS}
            onCar={view === "all" ? openCar : undefined}
          />
          <Status replay={replay} scene={scene} time={time} view={view} />
          <Transport state={state} duration={scene.duration} unit="Generation" dispatch={dispatch} />
        </div>
        <aside className="flex min-w-0 flex-col gap-3.5">
          {view !== "best" && <Picker replay={replay} selection={selection} unit="Generation" dispatch={dispatch} />}
          {view === "one" && <ParkingAid replay={replay} drive={chosen} time={time} />}
          <EntryList replay={replay} selection={selection} dispatch={dispatch} />
        </aside>
      </div>
      <Note>These lots are the same for every generation and have the full difficulty.</Note>
    </div>
  );
}
