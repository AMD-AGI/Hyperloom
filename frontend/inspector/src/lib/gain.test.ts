// SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

import { describe, expect, it } from "vitest";
import { fmtGain, gainRange, gainRows, gainTitle } from "./gain";
import type { Commit, Test, View } from "./types";

const commit = (commit_id: string, branch: string, gain_pct: number, merged_into: string | null) =>
  ({ commit_id, branch, parent_commit: "c0", request_id: `r-${commit_id}`, gain_pct, merged_into }) as Commit;
const judged = (commit_id: string, judged_at: number) => ({ request_id: `r-${commit_id}`, judged_at }) as Test;

describe("gain", () => {
  const metric = "output_throughput";
  const view = {
    summary: { commits: [commit("c2", "s2", -1.5, null), commit("c1", "s1", 4, "i1")] },
    tests: [judged("c2", 20), { request_id: "r-x", judged_at: null } as Test, judged("c1", 10)],
  } as unknown as View;

  it("orders the summary's commits as the gate graded their tests and filters to the picked branch", () => {
    expect(gainRows(view, null).map((c) => c.commit_id)).toEqual(["c1", "c2"]);
    expect(gainRows(view, "s2").map((c) => c.commit_id)).toEqual(["c2"]);
    expect(gainRows({ ...view, summary: { ...view.summary, commits: null } }, null)).toEqual([]);
  });

  it("always spans zero", () => {
    expect(gainRange(gainRows(view, null))).toEqual([-1.5, 4]);
    expect(gainRange([commit("c1", "s1", 4, null)])).toEqual([0, 4]);
    expect(gainRange([])).toEqual([0, 0]);
  });

  it("names the metric the gain was graded in", () => {
    const [c1, c2] = gainRows(view, null);
    expect(fmtGain(4)).toBe("+4%");
    expect(gainTitle(c1, metric)).toBe("c1 on s1: +4% output_throughput over c0 (test r-c1), merged into i1");
    expect(gainTitle(c2, metric)).toContain(`${fmtGain(-1.5)} output_throughput`);
  });
});
