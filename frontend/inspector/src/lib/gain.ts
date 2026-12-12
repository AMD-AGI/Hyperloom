// SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// The graded gain chart's data: each commit's gain over its parent commit, as the gate graded it in the session's
// metric.

import { fmtNum } from "./format";
import type { CommitGain, GradedGain } from "./types";

/** The commits in the order the gate graded them, on *branch* when one is picked. */
export const gainRows = (gain: GradedGain, branch: string | null): CommitGain[] =>
  gain.commits.filter((c) => !branch || c.branch === branch);

/** The chart's y range: zero and every gain, so a bar always starts at zero. */
export function gainRange(commits: CommitGain[]): [number, number] {
  const gains = commits.map((c) => c.gain_pct);
  return [Math.min(0, ...gains), Math.max(0, ...gains)];
}

export const fmtGain = (pct: number): string => `${pct >= 0 ? "+" : ""}${fmtNum(pct, 2)}%`;

/** What a bar says on hover. */
export function gainTitle(c: CommitGain, metric: string): string {
  const merged = c.merged_into ? `, merged into ${c.merged_into}` : ", not merged";
  return `${c.commit_id} on ${c.branch}: ${fmtGain(c.gain_pct)} ${metric} over ${c.parent_commit} (test ${c.request_id})${merged}`;
}
