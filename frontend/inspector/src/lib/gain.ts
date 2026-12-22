// SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// The graded gain chart's data: each commit's gain over its parent commit, as the gate graded it in the session's
// metric.

import { fmtNum } from "./format";
import type { Commit, View } from "./types";

/** The commits the blackboard shows, in the order the gate graded their tests, on *branch* when one is picked. */
export function gainRows(view: View, branch: string | null): Commit[] {
  const judged = new Map(view.tests.map((t) => [t.request_id, t.judged_at]));
  const gradedAt = (c: Commit): number => {
    const at = judged.get(c.request_id);
    if (at == null) throw new Error(`commit ${c.commit_id} has no judged test ${c.request_id} in the view`);
    return at;
  };
  return (view.summary.commits ?? [])
    .filter((c) => !branch || c.branch === branch)
    .sort((a, b) => gradedAt(a) - gradedAt(b));
}

/** The chart's y range: zero and every gain, so a bar always starts at zero. */
export function gainRange(commits: Commit[]): [number, number] {
  const gains = commits.map((c) => c.gain_pct);
  return [Math.min(0, ...gains), Math.max(0, ...gains)];
}

export const fmtGain = (pct: number): string => `${pct >= 0 ? "+" : ""}${fmtNum(pct, 2)}%`;

/** What a bar says on hover. */
export function gainTitle(c: Commit, metric: string): string {
  const merged = c.merged_into ? `, merged into ${c.merged_into}` : ", not merged";
  return `${c.commit_id} on ${c.branch}: ${fmtGain(c.gain_pct)} ${metric} over ${c.parent_commit} (test ${c.request_id})${merged}`;
}
