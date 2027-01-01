"use client";

import { useEffect, useRef, useState } from "react";
import type { Layers } from "@/lib/obstacles.ts";
import type { Scene } from "@/lib/player.ts";
import type { Replay } from "@/lib/replay.ts";
import { Stage, type CameraMode } from "@/lib/stage.ts";
import { Choice, Note } from "./ui";

const MODES: { value: CameraMode; label: string }[] = [
  { value: "free", label: "Free camera" },
  { value: "follow", label: "Follow" },
  { value: "driver", label: "Driver" },
];
const HELP: Record<CameraMode, string> = {
  free: "Drag to turn, scroll or pinch to zoom, drag with the right button or two fingers to move.",
  follow: "The camera flies behind one car. Drag to look at it from another side.",
  driver: "From the place of the car's own camera. Other cars are hidden, because each one drove alone.",
};
/** A longer movement of the pointer is a drag, not a click. */
const CLICK_MOVE_PX = 5;

type Props = {
  replay: Replay;
  scene: Scene;
  time: number;
  layers: Layers;
  onCar?: (car: number) => void;
};

export function Track3d({ replay, scene, time, layers, onCar }: Props) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const stage = useRef<Stage | null>(null);
  const pressed = useRef([0, 0]);
  const [mode, setMode] = useState<CameraMode>("free");
  const [chosen, setChosen] = useState<string | null>(null);
  const [unsupported, setUnsupported] = useState(false);

  // The best car comes last. Without a choice, the camera follows that one.
  const found = scene.items.findIndex((item) => !item.ghost && item.label === chosen);
  const followed = chosen && found >= 0 ? found : scene.items.length - 1;
  const latest = useRef({ scene, time, mode, followed, layers });
  useEffect(() => {
    latest.current = { scene, time, mode, followed, layers };
  }, [scene, time, mode, followed, layers]);

  useEffect(() => {
    let frame = 0;
    try {
      stage.current = new Stage(canvas.current!, replay);
    } catch {
      frame = requestAnimationFrame(() => setUnsupported(true));
      return () => cancelAnimationFrame(frame);
    }
    const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
    let last = performance.now();
    frame = requestAnimationFrame(function step(now) {
      const elapsed = Math.min(Math.max(now - last, 0) / 1000, 0.1);
      stage.current!.draw(latest.current, still ? 0 : now / 1000, elapsed);
      last = now;
      frame = requestAnimationFrame(step);
    });
    return () => {
      cancelAnimationFrame(frame);
      stage.current?.dispose();
      stage.current = null;
    };
  }, [replay]);

  /** Opens a car, or follows it where several generations are shown. */
  function click(event: React.MouseEvent) {
    const [x, y] = pressed.current;
    if (Math.hypot(event.clientX - x, event.clientY - y) > CLICK_MOVE_PX) return;
    const area = event.currentTarget.getBoundingClientRect();
    const index = stage.current?.itemAt(event.clientX - area.left, event.clientY - area.top);
    if (index === undefined || scene.items[index].ghost) return;
    const { car, label } = scene.items[index];
    if (car !== undefined) onCar?.(car);
    else if (label) {
      setChosen(label);
      setMode("follow");
    }
  }

  if (unsupported) {
    return <p role="alert">This browser cannot show 3D graphics. Please use the top view.</p>;
  }
  return (
    <div>
      <canvas
        ref={canvas}
        id="stage"
        role="img"
        aria-label="Track in 3D with the cars"
        onPointerDown={(e) => (pressed.current = [e.clientX, e.clientY])}
        onClick={click}
        className="aspect-square w-full rounded bg-[#050608]"
      />
      <div className="mt-2.5">
        <Choice label="Camera" options={MODES} value={mode} onChange={setMode} />
      </div>
      <Note>{HELP[mode]}</Note>
    </div>
  );
}
