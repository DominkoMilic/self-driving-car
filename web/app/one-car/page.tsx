import type { Metadata } from "next";
import { PageHeader, Pairs } from "@/components/history-parts";
import { OneCar } from "@/components/one-car";
import { Band, Facts, Note, Title } from "@/components/ui";
import result from "@/content/one-car.json";

export const metadata: Metadata = { title: "The finished car" };

const percent = (part: number, all: number) => `${((100 * part) / all).toFixed(1)}%`;

export default function OneCarPage() {
  const groups = Object.entries(result.groups as Record<string, Record<string, number>>);
  return (
    <>
      <PageHeader title="The finished car">
        <p>
          One car that parks forwards, backwards and sideways. It looks at how the green space lies beside the lane,
          chooses the way that fits, and then uses the small network that evolved for it. At a right angle both forwards
          and backwards are possible. Then it reverses, because that makes leaving easier.
        </p>
      </PageHeader>
      <main>
        <Band>
          <OneCar run="one-car" />
          <section id="result" className="mt-8">
            <Title>Test in {result.accepted.toLocaleString("en")} mixed lots</Title>
            <div className="mt-2 max-w-xl">
              <Facts
                facts={[
                  ["Parked", percent(result.parked, result.accepted)],
                  ["Touched a car", result.touched],
                  ["Refused before parking", `${result.refused} of ${result.lots}`],
                ]}
              />
            </div>
            <Note>
              The car had never seen these lots. Its sensors were noisy, it reacted late, its wheels were not quite
              straight, and it did not know exactly where the space was. Refused lots do not count as parked or as
              failed: there, the car could not measure the space well enough and did not try.
            </Note>
            <div className="mt-4 max-w-xl">
              <Pairs
                pairs={groups.map(([name, { refused = 0, parked = 0, ...failed }]) => [
                  name.replace("beside", "beside the lane").replace(/^./, (c) => c.toUpperCase()),
                  `${parked} of ${parked + Object.values(failed).reduce((a, b) => a + b, 0)}${refused ? `, ${refused} refused` : ""}`,
                ])}
              />
            </div>
          </section>
        </Band>
      </main>
    </>
  );
}
