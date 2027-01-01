import type { Dispatch } from "react";
import { choicesOf, type Action, type PlayerState } from "@/lib/player.ts";
import { Button, Checkbox, Select } from "./ui";

const SPEEDS = [0.5, 1, 2, 4, 8];

type Props = { state: PlayerState; duration: number; /** Without it, playback stays where it is. */ unit?: string; dispatch: Dispatch<Action> };

export function Transport({ state, duration, unit, dispatch }: Props) {
  const { replay, selection, time, playing, speed, auto } = state;
  const parking = selection.source === "parking";
  return (
    <div className="mt-1.5 flex flex-wrap items-center gap-x-3.5 gap-y-2.5 border-t border-line pt-2.5">
      <Button id="play" strong className="min-w-22" onClick={() => dispatch({ type: "play", playing: !playing })}>
        {playing ? "Pause" : "Play"}
      </Button>
      <Button id="restart" onClick={() => dispatch({ type: "restart" })}>
        Restart
      </Button>
      <input
        id="time"
        type="range"
        aria-label="Time"
        className="h-11 min-w-0 flex-[1_1_200px] accent-best"
        min={0}
        max={duration}
        step={0.01}
        value={time}
        onChange={(e) => dispatch({ type: "seek", time: Number(e.target.value) })}
      />
      <span className="min-w-13 tabular-nums">{time.toFixed(1)} s</span>
      <Select
        id="track"
        label={parking ? "Lot" : "Track"}
        value={selection.track}
        onChange={(e) => dispatch({ type: "select", change: { track: Number(e.target.value) } })}
      >
        {choicesOf(replay, selection).map((drive, i) => (
          <option key={i} value={i}>
            {i + 1} ({replay.lotOf(drive.track)?.kind ?? (drive.direction === 1 ? "anticlockwise" : "clockwise")})
          </option>
        ))}
      </Select>
      <Select
        id="speed"
        label="Speed"
        value={speed}
        onChange={(e) => dispatch({ type: "speed", speed: Number(e.target.value) })}
      >
        {SPEEDS.map((s) => (
          <option key={s} value={s}>
            {s}x
          </option>
        ))}
      </Select>
      {!parking && (
        <Checkbox
          label="Automatic driver"
          checked={selection.ghost}
          onChange={(ghost) => dispatch({ type: "select", change: { ghost } })}
        />
      )}
      {unit && selection.view !== "best" && (
        <Checkbox
          label={`Go to next ${unit.toLowerCase()} by itself`}
          checked={auto}
          onChange={(value) => dispatch({ type: "auto", auto: value })}
        />
      )}
    </div>
  );
}
