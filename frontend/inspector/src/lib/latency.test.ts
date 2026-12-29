// SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

import { describe, expect, it } from "vitest";
import { defaultLatency, latencyKeys, scatterPoints, tickDigits } from "./latency";
import type { RoundPoint } from "./types";

const point = (branch: string, metrics: Record<string, number>): RoundPoint => ({
  request_id: `r-${branch}`,
  branch,
  concurrency: 8,
  metrics,
});

describe("latency", () => {
  const points = [
    point("s1", { output_throughput: 900, tpot_p50_ms: 9, ttft_p50_ms: 40 }),
    point("s2", { output_throughput: 1200, e2el_mean_ms: 800 }),
    point("s2", { ttft_p50_ms: 30 }),
  ];

  it("offers the latencies the rounds report and starts on the median time to first token", () => {
    expect(latencyKeys(points)).toEqual(["e2el_mean_ms", "tpot_p50_ms", "ttft_p50_ms"]);
    expect(defaultLatency(latencyKeys(points))).toBe("ttft_p50_ms");
    expect(defaultLatency(["e2el_mean_ms"])).toBe("e2el_mean_ms");
    expect(defaultLatency([])).toBeNull();
  });

  it("plots only rounds with both metrics, on the picked branch", () => {
    expect(scatterPoints(points, "ttft_p50_ms", null).map((p) => [p.latency, p.throughput])).toEqual([[40, 900]]);
    expect(scatterPoints(points, "e2el_mean_ms", "s1")).toEqual([]);
    expect(scatterPoints(points, "e2el_mean_ms", "s2").map((p) => p.point.branch)).toEqual(["s2"]);
  });

  it("picks tick digits by span", () => {
    expect([tickDigits(100), tickDigits(5), tickDigits(0.5)]).toEqual([0, 1, 2]);
  });
});
