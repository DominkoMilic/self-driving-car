import type { Metadata } from "next";
import { PageHeader } from "@/components/history-parts";
import { OneCar } from "@/components/one-car";
import { Band, Facts, Note, Title } from "@/components/ui";
import result from "@/content/complete.json";

export const metadata: Metadata = { title: "Complete drive" };

const percent = (part: number, all: number) => `${((100 * part) / all).toFixed(1)}%`;

export default function CompletePage() {
  const tried = result.drives - result.refused;
  return (
    <>
      <PageHeader title="One complete drive">
        <p>
          Everything the car has learned, in one drive. It follows the road with its camera and goes around an obstacle.
          Then it sees the blue line, which leads off the road to a parking lot. It stops before the bar at the end of
          the line, measures where it stands, and parks in the green space.
        </p>
      </PageHeader>
      <main>
        <Band>
          <OneCar run="complete" />
          <section id="result" className="mt-8">
            <Title>Test on {result.drives.toLocaleString("en")} new tracks</Title>
            <div className="mt-2 max-w-xl">
              <Facts
                facts={[
                  ["Parked", percent(result.parked, tried)],
                  ["Touched something", result.touched],
                  ["Refused before parking", `${result.refused} of ${result.drives}`],
                ]}
              />
            </div>
            <Note>
              Every drive had a track, a lot and an obstacle that the car had never seen, other light and colours, noisy
              sensors, late commands and wheels that were not quite straight. Refused lots do not count as parked or as
              failed: there, the car could not measure the space well enough and did not try.
            </Note>
          </section>
        </Band>
      </main>
    </>
  );
}
