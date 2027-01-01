"use client";

import { memo, type Dispatch } from "react";
import { evolves, parkingOf, type Action, type Selection } from "@/lib/player.ts";
import type { Replay } from "@/lib/replay.ts";
import { LineChart, type Line, type Table } from "./line-chart";
import { Note, Title } from "./ui";

type Series = Omit<Line, "numbers">;
type Data = { series: Series[]; numbers: number[]; table: Table };

function parkingData(replay: Replay, selection: Selection): Data {
  const { stats, numbers } = parkingOf(replay, selection);
  const series: Series[] = [
    { name: "Best car", colour: "var(--color-best)", values: stats.map((s) => s.best) },
    { name: "Average car", colour: "var(--color-mean)", values: stats.map((s) => s.mean) },
  ];
  const rows = stats.map((s, i) =>
    [String(numbers[i]), s.best.toFixed(1), s.mean.toFixed(1), `${s.parked} of ${s.runs}`]);
  return { series, numbers, table: { head: ["Generation", "Best car", "Average car", "Parked"], rows } };
}

function chartData(replay: Replay, selection: Selection): Data {
  const { source } = selection;
  if (source === "parking") return parkingData(replay, selection);
  const { stats, showcase } = replay.meta;
  const evolution = source === "evolution";
  const series: Series[] = evolution
    ? [
        { name: "Best car", colour: "var(--color-best)", values: stats.map((s) => s.best) },
        { name: "Average car", colour: "var(--color-mean)", values: stats.map((s) => s.mean) },
        { name: "Automatic driver", colour: "var(--color-soft)", dashed: true, values: stats.map((s) => s.expert) },
      ]
    : [
        { name: "Network", colour: "var(--color-best)", values: showcase.training.map((t) => t.score) },
        {
          name: "Automatic driver",
          colour: "var(--color-soft)",
          dashed: true,
          values: showcase.training.map(() => showcase.expert.score),
        },
      ];
  const extra = evolution
    ? stats.map((s) => `${s.finished_runs} of ${s.runs}`)
    : showcase.trainingError.map((e) => e.toFixed(4));
  return {
    series,
    numbers: extra.map((_, i) => i),
    table: {
      head: [
        evolution ? "Generation" : "Round",
        ...series.map((s) => s.name),
        evolution ? "Laps finished" : "Steering error",
      ],
      rows: extra.map((e, i) => [String(i), ...series.map((s) => s.values[i].toFixed(1)), e]),
    },
  };
}

type Props = { replay: Replay; selection: Selection; dispatch: Dispatch<Action> };

export const ScoreChart = memo(function ScoreChart({ replay, selection, dispatch }: Props) {
  const { source, gen } = selection;
  const evolution = evolves(source);
  const unit = evolution ? "Generation" : "Round";
  const { series, numbers, table } = chartData(replay, selection);

  return (
    <section>
      <Title>{evolution ? "Score of every generation" : "Score after every round of training"}</Title>
      <Note>
        {source === "parking"
          ? "100 would be a car that stands perfectly in its space at once."
          : "100 would be a perfect lap: the whole distance, always in the centre, without any steering movement."}{" "}
        {source === "parking"
          ? "Every generation parks in new lots. At first the cars start close to the space, and the lots get harder as the cars get better. These are the scores of the evolution itself. The lots on this page are always the same and have the full difficulty."
          : evolution
          ? "Every generation drives on new tracks, so the lines go up and down a little."
          : "Round 0 is the untrained network."}{" "}
        Click the chart to open a {unit.toLowerCase()}.
      </Note>
      <LineChart
        lines={series.map((line) => ({ ...line, numbers }))}
        unit={unit}
        most={100}
        marked={numbers[Math.min(gen, numbers.length - 1)]}
        onPick={(number) => dispatch({ type: "open", gen: numbers.indexOf(number) })}
        table={table}
        label={`Scores by ${unit.toLowerCase()}`}
      />
    </section>
  );
});
