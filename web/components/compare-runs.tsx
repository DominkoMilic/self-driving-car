"use client";

import { useRouter, useSearchParams } from "next/navigation";
import { chosenRuns, compare, mergedRows, MOST_COMPARED, resultText, settingOf, type Run } from "@/lib/history.ts";
import { LineChart } from "./line-chart";
import { Note, Select, Title } from "./ui";

const COLOURS = ["var(--color-run-1)", "var(--color-run-2)", "var(--color-run-3)"];
const START = ["guard-sideways", "tune-sideways"];

/** The chosen runs are in the address, so a comparison can be shared. */
export function CompareRuns({ runs }: { runs: Run[] }) {
  const router = useRouter();
  const asked = useSearchParams().get("runs");
  const chosen = chosenRuns(runs, asked === null ? START : asked.split(","));
  const { charts, tests, otherScores } = compare(chosen);
  const settings = [...new Set(chosen.flatMap((run) => run.settings.map(([name]) => name)))];

  const choose = (place: number, id: string) => {
    const ids = chosen.map((run) => run.id);
    if (id) ids[place] = id;
    else ids.splice(place, 1);
    router.replace(`/history/compare?runs=${[...new Set(ids)].join(",")}`, { scroll: false });
  };

  const head = (
    <thead>
      <tr>
        <th className="py-2 pr-4 text-left" />
        {chosen.map((run, i) => (
          <th key={run.id} className="py-2 pr-4 text-left align-bottom">
            <span className="block w-8 border-t-4 pb-1" style={{ borderColor: COLOURS[i] }} />
            {run.title}
          </th>
        ))}
      </tr>
    </thead>
  );

  return (
    <>
      <div className="flex flex-wrap gap-x-6 gap-y-2.5">
        {Array.from({ length: Math.min(chosen.length + 1, MOST_COMPARED) }, (_, i) => (
          <Select
            key={i}
            label={`Run ${i + 1}`}
            className="max-w-64"
            value={chosen[i]?.id ?? ""}
            onChange={(e) => choose(i, e.target.value)}
          >
            <option value="">{chosen[i] ? "Remove" : "Choose"}</option>
            {runs.map((run) => (
              <option key={run.id} value={run.id} disabled={chosen.some((c, k) => k !== i && c.id === run.id)}>
                {run.title}
              </option>
            ))}
          </Select>
        ))}
      </div>

      {chosen.length === 0 && <p className="mt-6">Choose a run to begin.</p>}
      {chosen.length > 0 && (
        <>
          <section className="mt-8">
            <Title>Tests</Title>
            <Note>Only results in the same row come from the same test.</Note>
            <div className="overflow-x-auto">
              <table className="w-full min-w-lg border-collapse">
                {head}
                <tbody>
                  {tests.map(({ id, title, results }) => (
                    <tr key={id} className="border-t border-line align-top">
                      <th className="max-w-60 py-2 pr-4 text-left font-normal">{title}</th>
                      {results.map((test, i) => (
                        <td key={i} className="py-2 pr-4">
                          {test ? <><b className="tabular-nums">{resultText(test)}</b> {test.word}</> : <span className="text-soft">not tested</span>}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>

          <div className="mt-8 flex flex-col gap-8">
            {charts.map(({ id, title, unit, line, values }) => (
              <section key={id} className="min-w-0">
                <Title>{title}</Title>
                <Note>
                  {id === "share" ? "All cars of every generation." : id === "score" ? `The ${line.toLowerCase()} of every generation.` : id === "copied" ? "Higher is better." : "Lower is better."}
                  {id === "share" && chosen.length > 1 && " A lower line can also mean harder practice, or cars that vary more. To see which finished car is better, use the tests above."}
                </Note>
                <LineChart
                  lines={chosen.map((run, i) => ({ name: run.title, colour: COLOURS[i], numbers: run.numbers, values: values[i] }))}
                  unit={chosen[0].unit}
                  most={id === "error" ? undefined : 100}
                  digits={id === "error" ? 4 : 0}
                  suffix={unit}
                  label={title}
                  table={{
                    head: [chosen[0].unit, ...chosen.map((run) => run.title)],
                    rows: mergedRows(chosen.map((run) => run.numbers), values, id === "error" ? 4 : 1),
                  }}
                />
              </section>
            ))}
            {otherScores && (
              <Note>
                {chosen.every((run) => run.kind === "evolution")
                  ? "There is no chart of the scores, because these runs count their points in different ways."
                  : chosen.every((run) => run.kind === "training")
                    ? "There is no chart of the steering error, because these runs were checked on different images."
                    : "An evolution and a training have no curve in common."}
              </Note>
            )}
          </div>

          <section className="mt-8">
            <Title>Settings</Title>
            <div className="overflow-x-auto">
              <table className="w-full min-w-lg border-collapse text-sm">
                {head}
                <tbody>
                  {settings.map((name) => (
                    <tr key={name} className="border-t border-line">
                      <th className="py-1.5 pr-4 text-left font-normal text-soft">{name}</th>
                      {chosen.map((run) => (
                        <td key={run.id} className="py-1.5 pr-4 tabular-nums">{settingOf(run, name)?.toLocaleString("en") ?? ""}</td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </>
      )}
    </>
  );
}
