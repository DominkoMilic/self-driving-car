"use client";

import { mergedRows, type Run } from "@/lib/history.ts";
import { LineChart } from "./line-chart";
import { Note, Title } from "./ui";

const COLOURS = ["var(--color-best)", "var(--color-mean)"];

const NOTES: Record<Run["charts"][number]["id"], string> = {
  share: "All cars of a generation, and most of them are random variations of the good ones. So the finished car does better than this line.",
  score: "Every generation gets new tracks or lots, so the lines go up and down a little.",
  copied: "400 lots after every round. In round 0 it only saw how the finished car drives. After that, it drove by itself and was corrected.",
  difference: "Between its commands and those of the finished car. Steering and speed go from -1 to 1.",
  error: "Steering goes from -1 to 1. Round 0 is the untrained network.",
};

export function RunCharts({ run }: { run: Run }) {
  return run.charts.map((chart) => {
    const digits = chart.id === "error" || chart.id === "difference" ? 4 : 0;
    return (
      <section key={chart.id} className="min-w-0">
        <Title>{chart.title}</Title>
        <Note>{NOTES[chart.id]}</Note>
        <LineChart
          lines={chart.lines.map((line, i) => ({ ...line, colour: COLOURS[i], dashed: line.name === "Difficulty", numbers: run.numbers }))}
          unit={run.unit}
          most={chart.id === "error" ? undefined : 100}
          digits={digits}
          suffix={chart.unit}
          label={chart.title}
          table={{
            head: [run.unit, ...chart.lines.map((line) => line.name)],
            rows: mergedRows(chart.lines.map(() => run.numbers), chart.lines.map((line) => line.values), digits || 1),
          }}
        />
      </section>
    );
  });
}
