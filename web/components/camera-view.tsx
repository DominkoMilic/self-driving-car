"use client";

import { useEffect, useRef } from "react";
import { drawCamera } from "@/lib/draw-camera.ts";
import type { Replay } from "@/lib/replay.ts";
import type { Drive } from "@/lib/types.ts";
import { Note } from "./ui";

type Props = { replay: Replay; drive: Drive; time: number; obstacles: boolean };

export function CameraView({ replay, drive, time, obstacles }: Props) {
  const canvas = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    drawCamera(canvas.current!.getContext("2d")!, replay, drive, time, obstacles);
  }, [replay, drive, time, obstacles]);

  return (
    <div>
      <canvas
        ref={canvas}
        id="camera"
        width={640}
        height={480}
        role="img"
        aria-label="What the car's camera sees"
        className="w-full rounded bg-floor"
      />
      <Note>
        Camera view, redrawn from the recorded position. The network only sees the part inside the
        frame. The bar shows the steering.
      </Note>
    </div>
  );
}
