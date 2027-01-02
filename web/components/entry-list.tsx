import { memo, type Dispatch } from "react";
import {
  BEST_COLOUR, CAR_COLOUR, bestIndex, carNumber, carsOf, colourOf, comparable, entriesOf, entryName, evolves, numberOf, someGenerations,
  type Action, type Selection,
} from "@/lib/player.ts";
import type { Replay } from "@/lib/replay.ts";
import type { Entry } from "@/lib/types.ts";
import { Button, Title } from "./ui";

type Props = { replay: Replay; selection: Selection; dispatch: Dispatch<Action> };

/** The cars of one generation, or the generations to compare. Does not change during playback. */
export const EntryList = memo(function EntryList(props: Props) {
  if (props.selection.view === "best") return <Generations {...props} />;
  return evolves(props.selection.source) ? <Cars {...props} /> : null;
});

function Cars({ replay, selection, dispatch }: Props) {
  const cars = carsOf(replay, selection, selection.gen);
  const best = bestIndex(cars);
  const one = selection.view === "one";
  const order = [...cars.keys()].sort((a, b) => cars[b].score - cars[a].score);
  return (
    <div>
      <Title>{selection.source === "parking" ? "Some cars" : "Cars"} of generation {numberOf(replay, selection, selection.gen)}, by average score</Title>
      <Rows>
        {order.map((car) => (
          <Row
            key={car}
            name={`Car ${carNumber(cars, car)}`}
            entry={cars[car]}
            colour={car === best ? BEST_COLOUR : CAR_COLOUR}
            chosen={one && car === selection.car}
            onClick={() => dispatch({ type: "select", change: { view: "one", car }, keepTime: !one })}
          />
        ))}
      </Rows>
    </div>
  );
}

function Generations({ replay, selection, dispatch }: Props) {
  const { source, shown } = selection;
  const entries = entriesOf(replay, selection);
  const evolution = evolves(source);
  const all = comparable(replay, selection);
  const obstacles = source === "obstacles";
  const some = someGenerations(replay, selection);
  const presets: [string, number[]][] = [
    ["All", all],
    ["None", []],
    ...(some.length < all.length ? [[evolution ? `Every ${numberOf(replay, selection, 10)}th` : "Every 5th", some] as [string, number[]]] : []),
    ["First and last", [0, entries.length - 1]],
  ];
  return (
    <div>
      <Title>
        {obstacles
          ? "Show or hide setups"
          : `Show or hide ${evolution ? "generations" : "rounds"}, with average score`}
      </Title>
      {!obstacles && <div className="my-2 flex flex-wrap gap-1.5">
        {presets.map(([name, generations]) => (
          <Button key={name} onClick={() => dispatch({ type: "select", change: { shown: generations } })}>
            {name}
          </Button>
        ))}
      </div>}
      <Rows>
        {all.map((gen) => (
          <Row
            key={gen}
            name={entryName(replay, selection, gen)}
            result={
              obstacles
                ? `stops correctly on ${entries[gen].drives.filter((d) => d.end === "stopped").length} of ${entries[gen].drives.length} tracks`
                : undefined
            }
            entry={entries[gen]}
            colour={colourOf(gen, entries.length)}
            chosen={shown.includes(gen)}
            onClick={() => dispatch({ type: "toggle", gen })}
          />
        ))}
      </Rows>
    </div>
  );
}

function Rows({ children }: { children: React.ReactNode }) {
  return (
    <div id="list" className="mt-2 max-h-75 overflow-y-auto border-t border-line md:max-h-95">
      {children}
    </div>
  );
}

type RowProps = {
  name: string;
  entry: Entry;
  colour: string;
  chosen: boolean;
  /** Shown instead of the laps and the score. */
  result?: string;
  onClick: () => void;
};

function Row({ name, entry, colour, chosen, result, onClick }: RowProps) {
  const finished = entry.drives.filter((d) => d.end === "finished").length;
  const parked = entry.drives.filter((d) => d.end === "parked").length;
  const parking = typeof entry.drives[0].track === "string";
  return (
    <button
      type="button"
      aria-pressed={chosen}
      onClick={onClick}
      className="grid min-h-11 w-full grid-cols-[16px_minmax(0,1fr)_auto_auto] items-center gap-2.5 border-b border-line px-2 text-left hover:bg-panel aria-pressed:bg-panel aria-pressed:font-semibold"
    >
      <span
        className="size-3.5 rounded-full border-2"
        style={{ borderColor: colour, background: chosen ? colour : "none" }}
      />
      <span>{name}</span>
      <span className="text-sm text-soft">
        {result ?? (parking ? `parks in ${parked} of ${entry.drives.length} lots` : `finishes ${finished} of ${entry.drives.length} tracks`)}
      </span>
      {!result && <b className="tabular-nums">{entry.score.toFixed(0)}</b>}
    </button>
  );
}
