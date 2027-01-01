"use client";

import { memo, useState, type Dispatch, type PointerEvent } from "react";
import { evolves, parkingOf, type Action, type Selection } from "@/lib/player.ts";
import type { Replay } from "@/lib/replay.ts";
import { Note, Title } from "./ui";
import { useWidth } from "./use-width";

const HEIGHT = 260;
const LEFT = 34;
const RIGHT = 12;
const TOP = 12;
const BOTTOM = HEIGHT - 40;
const LEVELS = [0, 25, 50, 75, 100];

type Series = { name: string; colour: string; dashed?: boolean; values: number[] };
type Table = { head: string[]; rows: string[][] };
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
  const [box, width] = useWidth<HTMLDivElement>();
  const [hovered, setHovered] = useState<number | null>(null);
  const { source, gen } = selection;
  const evolution = evolves(source);
  const unit = evolution ? "Generation" : "Round";
  const { series, numbers, table } = chartData(replay, selection);
  const count = series[0].values.length;
  const low = Math.min(0, ...series.flatMap((s) => s.values));
  const x = (i: number) => LEFT + ((width - RIGHT - LEFT) * i) / Math.max(count - 1, 1);
  const y = (v: number) => BOTTOM - ((BOTTOM - TOP) * (v - low)) / (100 - low);
  // After a switch to fewer rounds, an old hovered place may not exist
  const marked = Math.min(hovered ?? gen, count - 1);
  const every = count > 30 ? 10 : 5;

  const at = (event: { clientX: number; currentTarget: Element }) => {
    const across = event.clientX - event.currentTarget.getBoundingClientRect().left - LEFT;
    const i = Math.round((across / (width - RIGHT - LEFT)) * (count - 1));
    return Math.min(count - 1, Math.max(0, i));
  };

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
      <div className="mt-2.5 mb-1 flex flex-wrap gap-x-5 gap-y-1 text-sm text-soft">
        {series.map((s) => (
          <span key={s.name} className="flex items-center gap-2">
            <span
              className="w-5 border-t-3"
              style={{ borderColor: s.colour, borderStyle: s.dashed ? "dashed" : "solid" }}
            />
            {s.name}
          </span>
        ))}
      </div>
      <div ref={box} id="chart" className="relative">
        {width > 0 && (
          <svg
            width={width}
            height={HEIGHT}
            role="img"
            aria-label={`Scores by ${unit.toLowerCase()}. The table below has the same numbers.`}
            className="block cursor-pointer touch-pan-y text-sm"
            onPointerMove={(e: PointerEvent<SVGSVGElement>) => setHovered(at(e))}
            onPointerLeave={() => setHovered(null)}
            onClick={(e) => dispatch({ type: "open", gen: at(e) })}
          >
            <g className="fill-soft">
              {LEVELS.map((v) => (
                <g key={v}>
                  <line x1={LEFT} x2={width - RIGHT} y1={y(v)} y2={y(v)} className="stroke-line" />
                  <text x={LEFT - 8} y={y(v) + 5} textAnchor="end">
                    {v}
                  </text>
                </g>
              ))}
              {[...Array(count).keys()]
                .filter((i) => i % every === 0)
                .map((i) => (
                  <text key={i} x={x(i)} y={BOTTOM + 20} textAnchor="middle">
                    {numbers[i]}
                  </text>
                ))}
              <text x={width - RIGHT} y={HEIGHT - 4} textAnchor="end">
                {unit}
              </text>
            </g>
            {series.map((s) => (
              <polyline
                key={s.name}
                points={s.values.map((v, i) => `${x(i)},${y(v)}`).join(" ")}
                fill="none"
                stroke={s.colour}
                strokeWidth={2}
                strokeLinejoin="round"
                strokeDasharray={s.dashed ? "5 5" : undefined}
              />
            ))}
            <line x1={x(marked)} x2={x(marked)} y1={TOP} y2={BOTTOM} className="stroke-ink" />
            {series.map((s) => (
              <circle
                key={s.name}
                cx={x(marked)}
                cy={y(s.values[marked])}
                r={4.5}
                fill={s.colour}
                strokeWidth={2}
                className="stroke-page"
              />
            ))}
          </svg>
        )}
        {hovered !== null && (
          <div
            id="tip"
            className="pointer-events-none absolute top-0 rounded bg-ink px-2.5 py-1.5 text-sm text-page"
            style={x(marked) < width / 2 ? { left: x(marked) + 10 } : { right: width - x(marked) + 10 }}
          >
            {unit} {numbers[marked]}
            {series.map((s) => (
              <div key={s.name}>
                {s.name}: {s.values[marked].toFixed(0)}
              </div>
            ))}
          </div>
        )}
      </div>
      <details>
        <summary className="min-h-11 pt-2.5">Show the numbers as a table</summary>
        <div className="max-h-90 overflow-auto">
          <table className="border-collapse tabular-nums">
            <thead>
              <tr>
                {table.head.map((name) => (
                  <th key={name} className="border-b border-line py-1 pr-3.5 text-right">
                    {name}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {table.rows.map((row) => (
                <tr key={row[0]}>
                  {row.map((cell, i) => (
                    <td key={i} className="border-b border-line py-1 pr-3.5 text-right">
                      {cell}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
    </section>
  );
});
