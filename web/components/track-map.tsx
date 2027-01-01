"use client";

import { useEffect, useRef } from "react";
import { drawMap, toFloor } from "@/lib/draw-map.ts";
import type { Layers } from "@/lib/obstacles.ts";
import type { Scene } from "@/lib/player.ts";
import type { Replay } from "@/lib/replay.ts";
import { useWidth } from "./use-width";

const MAX_CANVAS = 1400;
const CLICK_RADIUS_M = 0.4;

type Props = {
  replay: Replay;
  scene: Scene;
  time: number;
  layers: Layers;
  onCar?: (car: number) => void;
};

export function TrackMap({ replay, scene, time, layers, onCar }: Props) {
  const [box, width] = useWidth<HTMLDivElement>();
  const canvas = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const element = canvas.current;
    if (!element || !width) return;
    const size = Math.round(Math.min(width * window.devicePixelRatio, MAX_CANVAS));
    if (element.width !== size) element.width = element.height = size;
    drawMap(element.getContext("2d")!, replay, scene, time, size / width, layers);
  }, [replay, scene, time, width, layers]);

  /** Opens the car nearest to the click. The list next to the map does the same with buttons. */
  function open(event: React.MouseEvent) {
    const area = event.currentTarget.getBoundingClientRect();
    const across = (event.clientX - area.left) / area.width;
    const down = (event.clientY - area.top) / area.height;
    const [x, y] = toFloor(replay, scene, across, down);
    let nearest: number | undefined;
    let radius = CLICK_RADIUS_M;
    for (const { drive, car } of scene.items) {
      if (car === undefined) continue;
      const pose = replay.pose(drive, time);
      const distance = Math.hypot(pose.x - x, pose.y - y);
      if (distance < radius) [nearest, radius] = [car, distance];
    }
    if (nearest !== undefined) onCar?.(nearest);
  }

  return (
    <div ref={box} className="aspect-square w-full">
      <canvas
        ref={canvas}
        id="map"
        role="img"
        aria-label="Track seen from above with the cars"
        onClick={open}
        className={`size-full rounded bg-floor ${onCar ? "cursor-pointer" : ""}`}
      />
    </div>
  );
}
