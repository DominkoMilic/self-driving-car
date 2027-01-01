import { useMemo } from "react";
import { aidBands, atSpace, describe, LEVEL_BLINKS, LEVEL_COLOURS, warningsOf } from "@/lib/parking-aid.ts";
import type { Replay } from "@/lib/replay.ts";
import type { Point } from "@/lib/track.ts";
import type { Drive } from "@/lib/types.ts";

/** Pixels per metre. The car points up, and its left is on the left. */
const SCALE = 200;
const LABEL_M = 0.07;
const toSvg = ([forward, left]: Point): string => `${-left * SCALE},${-forward * SCALE}`;

type Props = { replay: Replay; drive: Drive; time: number };

/** The display that a driver would see: five levels and the distance in every direction. */
export function ParkingAid({ replay, drive, time }: Props) {
  const { aid } = replay.obstacles!.meta;
  const shapes = useMemo(() => aidBands(aid).map((bands) => bands.map((b) => b.map(toSvg).join(" "))), [aid]);
  const warnings = warningsOf(replay, drive, time);
  const [forward, halfLength, halfWidth] = aid.body;
  return (
    <figure id="aid">
      <svg viewBox="-145 -172 290 308" className="mx-auto block w-full max-w-80" role="img" aria-label={`Parking aid: ${describe(warnings)}`}>
        {warnings.map(({ space, level }, sensor) => {
          const [ahead, left] = atSpace(aid.angles[sensor], aid.limits[0] + LABEL_M, halfLength, halfWidth);
          return (
            <g key={sensor}>
              {shapes[sensor].map((points, i) => {
                const lit = i < level;
                const newest = i === level - 1;
                return (
                  <polygon
                    key={i}
                    points={points}
                    className={lit ? (newest ? "aid-blink" : "") : "fill-panel"}
                    style={lit ? { fill: LEVEL_COLOURS[i], animationDuration: `${1 / LEVEL_BLINKS[i]}s` } : undefined}
                  />
                );
              })}
              {level > 0 && (
                <text
                  x={-left * SCALE}
                  y={-(forward + ahead) * SCALE + 4}
                  textAnchor="middle"
                  className="fill-ink text-[13px] font-semibold tabular-nums"
                >
                  {Math.round(space * 100)}
                </text>
              )}
            </g>
          );
        })}
        <rect
          x={-halfWidth * SCALE}
          y={-(forward + halfLength) * SCALE}
          width={2 * halfWidth * SCALE}
          height={2 * halfLength * SCALE}
          rx={6}
          className="fill-ink"
        />
        <path d={`M-7 ${-(forward + halfLength) * SCALE + 18}l7 -9l7 9z`} className="fill-page" />
      </svg>
      <figcaption className="text-center font-medium">{describe(warnings)}</figcaption>
    </figure>
  );
}
