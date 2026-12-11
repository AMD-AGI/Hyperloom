// SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// The records related to a drawer selection: a test's decisions and files; a branch's tests, decisions, forks and
// merges, commits and files.

import { names } from "../tabs/rows";
import type { Artifact, BranchEdge, Commit, Decision, Test, View } from "../types";

/** A drawer lists at most this many artifacts; the Artifacts tab has the rest. */
export const DRAWER_ARTIFACTS = 200;

/** Whether *value*, or any value inside it, is the string *id*. */
function holds(value: unknown, id: string): boolean {
  if (value === id) return true;
  if (Array.isArray(value)) return value.some((v) => holds(v, id));
  if (value && typeof value === "object") return Object.values(value).some((v) => holds(v, id));
  return false;
}

/** The decisions whose detail names *id* (a test's request id, a commit) as one of its values. */
export const decisionsNaming = (decisions: Decision[], id: string): Decision[] =>
  decisions.filter((d) => holds(d.detail, id));

/** The files with a directory or file named *name*: a test's outputs, a branch's tree. */
export const artifactsNaming = (list: Artifact[], name: string): Artifact[] => list.filter((a) => names(a, name));

export interface BranchRelated {
  tests: Test[];
  decisions: Decision[];
  edges: BranchEdge[];
  commits: Commit[];
}

export function branchRelated(branch: string, view: View, decisions: Decision[]): BranchRelated {
  return {
    tests: view.tests.filter((t) => t.branch === branch),
    decisions: decisions.filter((d) => d.branch === branch),
    edges: view.graph.edges.filter((e) => e.source === branch || e.target === branch),
    commits: (view.summary.commits ?? []).filter((c) => c.branch === branch),
  };
}

/** The directory every path shares ("" when none), so a list can show each file relative to it. */
export function commonDir(paths: string[]): string {
  if (!paths.length) return "";
  let parts = paths[0].split("/").slice(0, -1);
  for (const p of paths.slice(1)) {
    const q = p.split("/");
    let i = 0;
    while (i < parts.length && i < q.length - 1 && parts[i] === q[i]) i++;
    parts = parts.slice(0, i);
  }
  return parts.length ? parts.join("/") + "/" : "";
}
