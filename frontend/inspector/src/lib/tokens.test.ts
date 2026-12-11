// SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

import { describe, expect, it } from "vitest";
import { byBranch, bySource, total } from "./tokens";
import type { UsageSource, UsageTotal } from "./types";

const usage = (
  branch: string,
  source: UsageSource,
  cost_usd: number,
  input: number,
  unpriced_rows = 0,
): UsageTotal => ({
  branch,
  source,
  rows: 1 + unpriced_rows,
  unpriced_rows,
  cost_usd,
  tokens: { input, output: 1, cache_read: 0, cache_write: 0, cache_write_1h: 0 },
});

describe("tokens", () => {
  const rows = [
    usage("s1", "specialist", 1.25, 10, 1),
    usage("s2", "specialist", 0.5, 20),
    usage("", "judge", 0.125, 30),
    usage("", "scorer", 0.125, 40),
  ];

  it("sums dollars and tokens by branch, the scheduler's own under its name", () => {
    expect(byBranch(rows).map((s) => [s.name, s.cost_usd, s.tokens, s.unpriced_rows])).toEqual([
      ["s1", 1.25, 11, 1],
      ["s2", 0.5, 21, 0],
      ["scheduler", 0.25, 72, 0],
    ]);
  });

  it("sums by source in the page's words", () => {
    expect(bySource(rows).map((s) => [s.name, s.cost_usd])).toEqual([
      ["specialist", 1.75],
      ["judge", 0.125],
      ["playbook author", 0.125],
    ]);
  });

  it("totals every row, and nothing without rows", () => {
    expect(total(rows)).toEqual({ name: "all", cost_usd: 2, tokens: 104, rows: 5, unpriced_rows: 1 });
    expect(total([])).toEqual({ name: "all", cost_usd: 0, tokens: 0, rows: 0, unpriced_rows: 0 });
  });
});
