import type { Metadata } from "next";
import { PageHeader, RunRow } from "@/components/history-parts";
import { Band, Facts, Note, Title } from "@/components/ui";
import { HISTORY } from "@/lib/content.ts";
import { chosenRuns, totals } from "@/lib/history.ts";

export const metadata: Metadata = { title: "Project history" };

export default function HistoryPage() {
  const { runs, drives, hours } = totals(HISTORY);
  return (
    <>
      <PageHeader title="Project history">
        <p>
          Everything that was trained and evolved, step by step, with what worked and what did not. Open a run to see its
          settings, its curve, its tests, and for the parking cars also some of their drives.
        </p>
      </PageHeader>
      <main>
        <Band>
          <div className="max-w-xl">
            <Facts
              facts={[
                ["Trainings and evolutions", runs],
                ["Drives in all evolutions", drives.toLocaleString("en")],
                ["Hours of computing", hours.toFixed(0)],
              ]}
            />
          </div>
          <ol className="mt-8">
            {HISTORY.steps.map((step) => (
              <li key={step.id} className="grid gap-x-8 gap-y-2 border-t-3 border-ink py-5 md:grid-cols-[minmax(0,1fr)_minmax(0,1.3fr)]">
                <div>
                  <Title>{step.title}</Title>
                  <p className="mt-1.5">{step.tried}</p>
                  <p className="mt-2 font-medium">{step.found}</p>
                  <Note>Details: &ldquo;{step.log}&rdquo; in docs/LOG.md</Note>
                </div>
                <div>{chosen(step.runs).map((run) => <RunRow key={run.id} run={run} />)}</div>
              </li>
            ))}
          </ol>
          <section className="border-t-3 border-ink py-5">
            <Title>False starts</Title>
            <Note>These runs stopped before they had learned anything, so they have no page.</Note>
            <dl className="mt-2 max-w-[75ch]">
              {HISTORY.falseStarts.map(({ run, reason }) => (
                <div key={run} className="border-b border-line py-2">
                  <dt className="text-sm break-all text-soft">{run}</dt>
                  <dd>{reason}</dd>
                </div>
              ))}
            </dl>
          </section>
        </Band>
      </main>
    </>
  );
}

const chosen = (ids: string[] = []) => ids.flatMap((id) => chosenRuns(HISTORY.runs, [id]));
