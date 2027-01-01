import { useEffect, type Dispatch } from "react";
import type { Action } from "@/lib/player.ts";

/** Longest step of the playback, so that it does not jump after the tab was hidden. */
const MAX_STEP_S = 0.1;

/** Moves the time on while it plays. */
export function usePlayback(playing: boolean, dispatch: Dispatch<Action>) {
  useEffect(() => {
    if (!playing) return;
    let last = performance.now();
    let frame = requestAnimationFrame(function step(now) {
      dispatch({ type: "tick", seconds: Math.min(Math.max(now - last, 0) / 1000, MAX_STEP_S) });
      last = now;
      frame = requestAnimationFrame(step);
    });
    return () => cancelAnimationFrame(frame);
  }, [playing, dispatch]);
}
