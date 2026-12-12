// SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// The Tokens tab's data: the blackboard's LLM usage rows, summed by branch or by source.

import type { TokenCounts, UsageSource, UsageTotal } from "./types";

/** What the page calls each source of LLM spend (the playbook author's is stored as "scorer"). */
export const SOURCE_NAMES: Record<UsageSource, string> = {
  specialist: "specialist",
  judge: "judge",
  resolver: "merge resolver",
  critic: "fix critic",
  scorer: "playbook author",
  curator: "lesson curator",
};

/** The scheduler's own spend has no branch. */
export const branchName = (branch: string): string => branch || "scheduler";

export const tokenSum = (t: TokenCounts): number =>
  t.input + t.output + t.cache_read + t.cache_write + t.cache_write_1h;

export interface Spend {
  name: string;
  cost_usd: number;
  tokens: number;
  rows: number;
  unpriced_rows: number;
}

/** The usage summed by *name*, the most dollars first. */
export function spendBy(usage: UsageTotal[], name: (u: UsageTotal) => string): Spend[] {
  const by = new Map<string, Spend>();
  for (const u of usage) {
    const key = name(u);
    const s = by.get(key) ?? { name: key, cost_usd: 0, tokens: 0, rows: 0, unpriced_rows: 0 };
    by.set(key, {
      name: key,
      cost_usd: s.cost_usd + u.cost_usd,
      tokens: s.tokens + tokenSum(u.tokens),
      rows: s.rows + u.rows,
      unpriced_rows: s.unpriced_rows + u.unpriced_rows,
    });
  }
  return [...by.values()].sort((a, b) => b.cost_usd - a.cost_usd || a.name.localeCompare(b.name));
}

export const byBranch = (usage: UsageTotal[]): Spend[] => spendBy(usage, (u) => branchName(u.branch));
export const bySource = (usage: UsageTotal[]): Spend[] => spendBy(usage, (u) => SOURCE_NAMES[u.source]);
export const total = (usage: UsageTotal[]): Spend =>
  spendBy(usage, () => "all")[0] ?? { name: "all", cost_usd: 0, tokens: 0, rows: 0, unpriced_rows: 0 };
