import type { Metadata } from "next";
import Link from "next/link";
import { notFound } from "next/navigation";
import { PageHeader, Pairs, statusText, TestCard } from "@/components/history-parts";
import { RunCharts } from "@/components/run-charts";
import { RunReplay } from "@/components/run-replay";
import { Band, Note, Title } from "@/components/ui";
import { HISTORY } from "@/lib/content.ts";

type Props = { params: Promise<{ run: string }> };

export const dynamicParams = false;
export const generateStaticParams = () => HISTORY.runs.map(({ id }) => ({ run: id }));

const find = async ({ params }: Props) => {
  const { run: id } = await params;
  return HISTORY.runs.findIndex((run) => run.id === id);
};

export async function generateMetadata(props: Props): Promise<Metadata> {
  return { title: HISTORY.runs[await find(props)]?.title };
}

export default async function RunPage(props: Props) {
  const index = await find(props);
  const run = HISTORY.runs[index];
  if (!run) notFound();
  const from = HISTORY.runs.find(({ id }) => id === run.from);
  const later = HISTORY.runs.filter((other) => other.from === run.id);
  const neighbours = [["Before", HISTORY.runs[index - 1]], ["After", HISTORY.runs[index + 1]]] as const;
  const link = "font-medium underline underline-offset-3";
  return (
    <>
      <PageHeader title={run.title}>
        <p>{run.goal}</p>
      </PageHeader>
      <main>
        <Band>
          <p className="max-w-[75ch] text-lg">
            <b>{statusText(run)}.</b> {run.result}
          </p>
          <div className="mt-3 flex flex-wrap gap-x-6 gap-y-1">
            {from && <p>Builds on <Link className={link} href={`/history/${from.id}`}>{from.title}</Link></p>}
            {later.map((other) => (
              <p key={other.id}>Continued in <Link className={link} href={`/history/${other.id}`}>{other.title}</Link></p>
            ))}
            <p><Link className={link} href={`/history/compare?runs=${[from?.id, run.id].filter(Boolean).join(",")}`}>Compare with other runs</Link></p>
          </div>

          <div className="mt-8 grid gap-x-10 gap-y-8 md:grid-cols-[minmax(0,1.6fr)_minmax(0,1fr)]">
            <div className="flex min-w-0 flex-col gap-8">
              <RunCharts run={run} />
            </div>
            <div className="flex min-w-0 flex-col gap-8">
              <section>
                <Title>Tests</Title>
                {run.tests.length === 0 && <Note>This run was not tested on its own.</Note>}
                <div className="mt-2 flex flex-col gap-5">{run.tests.map((test) => <TestCard key={test.id} test={test} />)}</div>
              </section>
              <section>
                <Title>Settings</Title>
                <Pairs pairs={[...run.settings, ["Hours of computing", run.hours], ["Started (UTC)", run.date], ["Code version", run.commit]]} />
                <p className="text-sm break-all text-soft">runs/{run.run}</p>
              </section>
            </div>
          </div>

          {(run.replay || run.id === "evolution" || run.id === "m6") && (
            <section className="mt-10">
              <Title>Watch it</Title>
              {run.replay ? (
                <>
                  <Note>
                    Some generations of this run, each with its best car and a few others.
                    {run.page && " More of them are on the page “Watch the cars”."}
                  </Note>
                  <RunReplay id={run.id} />
                </>
              ) : (
                <p className="mt-1.5">Its drives are on the page <Link className={link} href="/">Watch the cars</Link>.</p>
              )}
            </section>
          )}

          <nav aria-label="Other runs" className="mt-10 flex flex-wrap justify-between gap-4 border-t border-line pt-4">
            {neighbours.map(([name, other]) =>
              other && <Link key={name} className={link} href={`/history/${other.id}`}>{name}: {other.title}</Link>)}
          </nav>
        </Band>
      </main>
    </>
  );
}
