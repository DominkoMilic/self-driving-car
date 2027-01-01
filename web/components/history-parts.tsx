import Link from "next/link";
import { mainTest, resultText, type Run, type RunTest } from "@/lib/history.ts";
import { Band } from "./ui";

export function PageHeader({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <header className="bg-band text-on-band">
      <Band>
        <h1 className="font-title text-4xl leading-none font-bold sm:text-5xl">{title}</h1>
        <div className="mt-2.5 max-w-[75ch]">{children}</div>
      </Band>
    </header>
  );
}

const STATUS = { finished: "Finished", stopped: "Stopped early", running: "Still running" };
export const statusText = (run: Run) => STATUS[run.status];

/** One row that opens the page of a run. */
export function RunRow({ run }: { run: Run }) {
  const test = mainTest(run);
  return (
    <Link
      href={`/history/${run.id}`}
      className="grid grid-cols-[minmax(0,1fr)_auto] gap-x-4 border-b border-line px-2 py-2.5 first:border-t hover:bg-panel"
    >
      <span className="font-semibold">{run.title}</span>
      {test ? (
        <b className="text-right tabular-nums">{resultText(test)}</b>
      ) : (
        <span className="text-right text-soft">{run.status === "running" ? "running" : "not tested"}</span>
      )}
      <span className="text-sm text-soft">{run.goal}</span>
      <span className="max-w-40 text-right text-sm text-soft">{test && `${test.word}, ${test.title}`}</span>
    </Link>
  );
}

export function TestCard({ test }: { test: RunTest }) {
  return (
    <div className="border-t border-line pt-2.5">
      <h3 className="font-semibold">{test.title}</h3>
      <p>
        <b className="font-title text-4xl leading-tight font-semibold">{resultText(test)}</b> {test.word}
        {test.total >= 1000 && <span className="text-soft"> ({test.good.toLocaleString("en")} of {test.total.toLocaleString("en")})</span>}
      </p>
      <Pairs pairs={test.facts} />
    </div>
  );
}

export function Pairs({ pairs }: { pairs: [string, string | number][] }) {
  return (
    <dl className="text-sm">
      {pairs.map(([name, value]) => (
        <div key={name} className="flex justify-between gap-4 border-b border-line py-1.5 last:border-0">
          <dt className="text-soft">{name}</dt>
          <dd className="text-right tabular-nums">{typeof value === "number" ? value.toLocaleString("en") : value}</dd>
        </div>
      ))}
    </dl>
  );
}
