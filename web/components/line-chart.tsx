"use client";

import { useState, type PointerEvent } from "react";
import { nearestAt, ticksOf } from "@/lib/chart.ts";
import { useWidth } from "./use-width";

const HEIGHT = 260;
const LEFT = 42;
const RIGHT = 12;
const TOP = 12;
const BOTTOM = HEIGHT - 40;

/** Every line has its own places on the x axis, so lines of different lengths fit together. */
export type Line = { name: string; colour: string; dashed?: boolean; numbers: number[]; values: number[] };
export type Table = { head: string[]; rows: string[][] };

type Props = {
  lines: Line[];
  /** What the x axis counts, for example "Generation". */
  unit: string;
  /** Top of the y axis. Without it, the largest value decides. */
  most?: number;
  digits?: number;
  /** Written after a value, for example "%". */
  suffix?: string;
  /** This number is marked while the pointer is somewhere else. */
  marked?: number;
  onPick?: (number: number) => void;
  table: Table;
  label: string;
};

export function LineChart({ lines, unit, most, digits = 0, suffix = "", marked, onPick, table, label }: Props) {
  const [box, width] = useWidth<HTMLDivElement>();
  const [hovered, setHovered] = useState<number | null>(null);
  const values = lines.flatMap((line) => line.values);
  const last = Math.max(1, ...lines.map((line) => line.numbers.at(-1) ?? 0));
  const ticks = ticksOf(Math.min(0, ...values), most ?? Math.max(...values));
  const [low, high] = [Math.min(ticks[0], ...values), ticks.at(-1)!];
  const x = (number: number) => LEFT + ((width - RIGHT - LEFT) * number) / last;
  const y = (value: number) => BOTTOM - ((BOTTOM - TOP) * (value - low)) / (high - low);
  const text = (value: number, places = digits) => `${value.toFixed(places)}${suffix}`;
  const step = ticks[1] - ticks[0];
  const tickDigits = step < 1 ? Math.ceil(-Math.log10(step)) : 0;

  const all = [...new Set(lines.flatMap((line) => line.numbers))].sort((a, b) => a - b);
  const shown = hovered === null ? marked : all[nearestAt(all, Math.min(hovered, last))];
  const points = shown === undefined ? [] : lines.flatMap((line) => {
    if (shown > (line.numbers.at(-1) ?? -1)) return []; // this line has ended
    const i = nearestAt(line.numbers, shown);
    return [{ line, number: line.numbers[i], value: line.values[i] }];
  });

  const at = (event: { clientX: number; currentTarget: Element }) => {
    const across = event.clientX - event.currentTarget.getBoundingClientRect().left - LEFT;
    return Math.min(last, Math.max(0, (across / (width - RIGHT - LEFT)) * last));
  };

  return (
    <div>
      {lines.length > 1 && (
        <div className="mt-2.5 mb-1 flex flex-wrap gap-x-5 gap-y-1 text-sm text-soft">
          {lines.map((line) => (
            <span key={line.name} className="flex items-center gap-2">
              <span
                className="w-5 border-t-3"
                style={{ borderColor: line.colour, borderStyle: line.dashed ? "dashed" : "solid" }}
              />
              {line.name}
            </span>
          ))}
        </div>
      )}
      <div ref={box} data-chart className="relative" style={{ minHeight: HEIGHT }}>
        {width > 0 && (
          <svg
            width={width}
            height={HEIGHT}
            role="img"
            aria-label={`${label}. The table below has the same numbers.`}
            className={`block touch-pan-y text-sm ${onPick ? "cursor-pointer" : ""}`}
            onPointerMove={(e: PointerEvent<SVGSVGElement>) => setHovered(at(e))}
            onPointerLeave={() => setHovered(null)}
            onClick={onPick && ((e) => onPick(all[nearestAt(all, at(e))]))}
          >
            <g className="fill-soft">
              {ticks.map((v) => (
                <g key={v}>
                  <line x1={LEFT} x2={width - RIGHT} y1={y(v)} y2={y(v)} className="stroke-line" />
                  <text x={LEFT - 8} y={y(v) + 5} textAnchor="end">
                    {text(v, tickDigits)}
                  </text>
                </g>
              ))}
              {ticksOf(0, last).filter((n) => n <= last && Number.isInteger(n)).map((n) => (
                <text key={n} x={x(n)} y={BOTTOM + 20} textAnchor="middle">
                  {n}
                </text>
              ))}
              <text x={width - RIGHT} y={HEIGHT - 4} textAnchor="end">
                {unit}
              </text>
            </g>
            {lines.map((line) => (
              <polyline
                key={line.name}
                points={line.values.map((v, i) => `${x(line.numbers[i])},${y(v)}`).join(" ")}
                fill="none"
                stroke={line.colour}
                strokeWidth={2}
                strokeLinejoin="round"
                strokeDasharray={line.dashed ? "5 5" : undefined}
              />
            ))}
            {shown !== undefined && <line x1={x(shown)} x2={x(shown)} y1={TOP} y2={BOTTOM} className="stroke-ink" />}
            {points.map(({ line, number, value }) => (
              <circle
                key={line.name}
                cx={x(number)}
                cy={y(value)}
                r={4.5}
                fill={line.colour}
                strokeWidth={2}
                className="stroke-page"
              />
            ))}
          </svg>
        )}
        {hovered !== null && shown !== undefined && (
          <div
            data-tip
            className="pointer-events-none absolute top-0 rounded bg-ink px-2.5 py-1.5 text-sm text-page"
            style={x(shown) < width / 2 ? { left: x(shown) + 10 } : { right: width - x(shown) + 10 }}
          >
            {unit} {shown}
            {points.map(({ line, value }) => (
              <div key={line.name}>
                {line.name}: {text(value)}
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
    </div>
  );
}
