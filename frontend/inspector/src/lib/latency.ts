// SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// What the throughput scatter plots of the measured rounds: output throughput up, the latency picked across.

import type { RoundPoint } from "./types";

/** The round metric plotted up, as report.json names it. */
export const THROUGHPUT = "output_throughput";
const PREFERRED_LATENCY = "ttft_p50_ms";

/** The latencies the points carry (report.json's keys in milliseconds), in name order. */
export function latencyKeys(points: RoundPoint[]): string[] {
  return [...new Set(points.flatMap((p) => Object.keys(p.metrics)).filter((k) => k.endsWith("_ms")))].sort();
}

/** The latency shown first: the median time to first token, or the first there is. */
export const defaultLatency = (keys: string[]): string | null =>
  keys.includes(PREFERRED_LATENCY) ? PREFERRED_LATENCY : (keys[0] ?? null);

export interface ScatterPoint {
  latency: number;
  throughput: number;
  point: RoundPoint;
}

/** The points on *branch* (all when none is picked) that carry both the throughput and *latency*. */
export function scatterPoints(points: RoundPoint[], latency: string, branch: string | null): ScatterPoint[] {
  return points
    .filter((p) => (!branch || p.branch === branch) && p.metrics[latency] != null && p.metrics[THROUGHPUT] != null)
    .map((p) => ({ latency: p.metrics[latency], throughput: p.metrics[THROUGHPUT], point: p }));
}

/** Digits for axis ticks over *span*: whole numbers for a wide range, decimals when a few units is all there is. */
export const tickDigits = (span: number): number => (span >= 20 ? 0 : span >= 2 ? 1 : 2);
