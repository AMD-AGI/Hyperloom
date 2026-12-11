// SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Graph edges: the forks and merges between branches, one drawn edge per ordered pair of branches and kind.

import type { BranchEdge } from "../types";
import { branchId } from "./nodes";

const pairKey = (source: string, target: string): string => `${source}>${target}`;

export interface PairEdge {
  id: string;
  /** Graph node ids. */
  source: string;
  target: string;
  kind: BranchEdge["kind"];
  /** "fork", or "merge ×n" for several. */
  label: string;
  /** The commits forked from or merged, oldest first. */
  commits: string[];
  /** Whether the reverse pair has an edge too; the pair is bent further apart then. */
  back: boolean;
}

/** One edge per ordered pair of branches and kind, in the order the first of each happened. */
export function pairEdges(edges: BranchEdge[]): PairEdge[] {
  const groups = new Map<string, BranchEdge[]>();
  for (const e of edges) {
    const k = `${pairKey(e.source, e.target)}:${e.kind}`;
    groups.set(k, [...(groups.get(k) ?? []), e]);
  }
  const pairs = new Set(edges.map((e) => pairKey(e.source, e.target)));
  return [...groups.entries()].map(([id, list]) => {
    const { source, target, kind } = list[0];
    return {
      id,
      source: branchId(source),
      target: branchId(target),
      kind,
      label: list.length > 1 ? `${kind} ×${list.length}` : kind,
      commits: list.map((e) => e.commit),
      back: pairs.has(pairKey(target, source)),
    };
  });
}

/** Stroke width by how many forks or merges an edge stands for, on a log scale. */
export const strokeWidth = (count: number): number => Math.min(5, 1 + Math.log2(Math.max(1, count)));
