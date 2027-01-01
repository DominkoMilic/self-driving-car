"use client";

import { useEffect, useState } from "react";
import { loadReplay, type Replay } from "@/lib/replay.ts";
import { Player } from "./player";
import { Band } from "./ui";

export function ReplayLoader() {
  const [replay, setReplay] = useState<Replay | null>(null);
  const [error, setError] = useState("");

  useEffect(() => {
    let mounted = true;
    loadReplay().then(
      (loaded) => mounted && setReplay(loaded),
      (reason: Error) => mounted && setError(reason.message),
    );
    return () => {
      mounted = false;
    };
  }, []);

  if (replay) return <Player replay={replay} />;
  return (
    <>
      <header className="bg-band text-on-band">
        <Band>
          <h1 className="font-title text-4xl font-bold sm:text-5xl">Cars learning to drive</h1>
        </Band>
      </header>
      <main>
        <Band>
          <p role="status">{error || "Loading the recorded drives (about 10 MB)"}</p>
        </Band>
      </main>
    </>
  );
}
