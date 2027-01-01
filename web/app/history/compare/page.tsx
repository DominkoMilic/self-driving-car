import type { Metadata } from "next";
import { Suspense } from "react";
import { CompareRuns } from "@/components/compare-runs";
import { PageHeader } from "@/components/history-parts";
import { Band } from "@/components/ui";
import { HISTORY } from "@/lib/content.ts";

export const metadata: Metadata = { title: "Compare" };

export default function ComparePage() {
  return (
    <>
      <PageHeader title="Compare">
        <p>Put up to three trainings or evolutions side by side.</p>
      </PageHeader>
      <main>
        <Band>
          <Suspense>
            <CompareRuns runs={HISTORY.runs} />
          </Suspense>
        </Band>
      </main>
    </>
  );
}
