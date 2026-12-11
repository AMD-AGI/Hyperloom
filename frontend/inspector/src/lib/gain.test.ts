// SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

import { describe, expect, it } from "vitest";
import { fmtGain, gainRange, gainRows, gainTitle } from "./gain";
import type { CommitGain, GradedGain } from "./types";

const commit = (commit_id: string, branch: string, gain_pct: number, merged_into: string | null): CommitGain => ({
  commit_id,
  branch,
  parent_commit: "c0",
  request_id: `r-${commit_id}`,
  gain_pct,
  merged_into,
  at: 1,
});

describe("gain", () => {
  const gain: GradedGain = {
    metric: "output_throughput",
    baseline: 1000,
    commits: [commit("c1", "s1", 4, "i1"), commit("c2", "s2", -1.5, null)],
  };

  it("keeps the graded order and filters to the picked branch", () => {
    expect(gainRows(gain, null).map((c) => c.commit_id)).toEqual(["c1", "c2"]);
    expect(gainRows(gain, "s2").map((c) => c.commit_id)).toEqual(["c2"]);
  });

  it("always spans zero", () => {
    expect(gainRange(gain.commits)).toEqual([-1.5, 4]);
    expect(gainRange([commit("c1", "s1", 4, null)])).toEqual([0, 4]);
    expect(gainRange([])).toEqual([0, 0]);
  });

  it("names the metric the gain was graded in", () => {
    expect(fmtGain(4)).toBe("+4%");
    expect(gainTitle(gain.commits[0], gain.metric)).toBe(
      "c1 on s1: +4% output_throughput over c0 (test r-c1), merged into i1",
    );
    expect(gainTitle(gain.commits[1], gain.metric)).toContain(`${fmtGain(-1.5)} output_throughput`);
  });
});
