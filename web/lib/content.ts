// The history is part of the built pages, so they need no loading.
import data from "@/content/history.json";
import type { History } from "./history.ts";

export const HISTORY = data as unknown as History;
