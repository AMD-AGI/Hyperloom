// SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// What fits the graph in its canvas, and what counts as the viewer moving it.

import type { OnMove, Rect, Viewport } from "@xyflow/svelte";
import { NH, NW, type Positions } from "./layout";

/** The farthest, in pixels, the pointer may slip while a press still counts as a click: Svelte Flow's own default. */
export const CLICK_SLIP = 1;

/** The box around the nodes at *pos*, their centres. */
export function bounds(pos: Positions): Rect {
  const xs = Object.values(pos).map((p) => p.x);
  const ys = Object.values(pos).map((p) => p.y);
  const [x, y] = [Math.min(...xs) - NW / 2, Math.min(...ys) - NH / 2];
  return { x, y, width: Math.max(...xs) + NW / 2 - x, height: Math.max(...ys) + NH / 2 - y };
}

/** Whether the viewer panned or zoomed from *from* to *to*. A move the page makes itself has no *event*, and a click
 *  that slips drags the canvas along by as much. */
export function viewerMoved(event: Parameters<OnMove>[0], from: Viewport, to: Viewport): boolean {
  return !!event && (to.zoom !== from.zoom || Math.hypot(to.x - from.x, to.y - from.y) > CLICK_SLIP);
}
