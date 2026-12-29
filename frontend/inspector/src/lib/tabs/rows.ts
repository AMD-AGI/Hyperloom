// SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Rows for the tabs: filtering to the selected branch, ordering, and the artifact tree's grouping.

import type { Artifact, Claim, Decision, JudgeCall, Test } from "../types";

/** Stream tabs show at most this many rows, newest first. */
export const MAX_ROWS = 1000;
/** Lists longer than this skip the FLIP reordering and the new-row highlight. */
export const ANIMATE_MAX = 200;
/** A collapsed large subtree builds at most this many rows when opened; the search box narrows the rest. */
export const BULK_ROWS = 300;

const newestFirst = <T>(rows: T[]): T[] => rows.slice(-MAX_ROWS).reverse();

/** Tests, newest request first, on *branch* when one is picked. */
export function testRows(tests: Test[], branch: string | null): Test[] {
  return tests.filter((t) => !branch || t.branch === branch).sort((a, b) => b.requested_at - a.requested_at);
}

/** Decisions, newest first, about *branch* when one is picked. */
export function decisionRows(decisions: Decision[], branch: string | null): Decision[] {
  return newestFirst(branch ? decisions.filter((d) => d.branch === branch) : decisions);
}

/** Claims held by *branch* when one is picked, newest first. */
export function claimRows(claims: Claim[], branch: string | null): Claim[] {
  return claims.filter((c) => !branch || c.holder === branch).sort((a, b) => b.acquired_at - a.acquired_at);
}

export const judgeRows = (calls: JudgeCall[]): JudgeCall[] => newestFirst(calls);

/** The first 12 characters of a commit or request id, enough to tell them apart on a page. */
export const shortId = (id: string | null | undefined): string => (id ? id.slice(0, 12) : "");

/** Up to `n` keys from the first rows of a JSONL page, in first-seen order. */
export function jsonlKeys(rows: Record<string, unknown>[], n = 8): string[] {
  const keys: string[] = [];
  for (const row of rows.slice(0, 50))
    for (const k of Object.keys(row)) if (!keys.includes(k) && keys.length < n) keys.push(k);
  return keys;
}

// ---- artifact tree -----------------------------------------------------------------------------------------

export interface BulkTree {
  root: string;
  name: string;
  files: Artifact[];
  bytes: number;
}
export interface DirGroup {
  /** The session's top-level directory, or "" for its top-level files. */
  dir: string;
  files: Artifact[];
  trees: BulkTree[];
}
export interface TreeQuery {
  q: string;
  type: string;
  /** A branch or a test id: only files with a path segment of that name. */
  naming: string | null;
}

/** Whether *a*'s path has a directory or file named exactly *name*: a branch's or a test's own files. */
export const names = (a: Artifact, name: string): boolean => a.path.split("/").includes(name);

export function filterArtifacts(list: Artifact[], { q, type, naming }: TreeQuery): Artifact[] {
  const needle = q.toLowerCase();
  return list.filter(
    (a) =>
      (!needle || a.path.toLowerCase().includes(needle)) && (!type || a.type === type) && (!naming || names(a, naming)),
  );
}

const topDir = (a: Artifact): string => (a.path.includes("/") ? a.path.slice(0, a.path.indexOf("/")) : "");

/** Appends *value* to *key*'s list in *map* in place: a listing holds up to tens of thousands of files. */
function append<K, V>(map: Map<K, V[]>, key: K, value: V): void {
  const list = map.get(key);
  if (list) list.push(value);
  else map.set(key, [value]);
}

/** Files by top-level directory, top-level files first, with files under a large subtree collapsed into one tree. */
export function groupArtifacts(list: Artifact[]): DirGroup[] {
  const by = new Map<string, Artifact[]>();
  for (const a of list) append(by, topDir(a), a);
  return [...by.keys()].sort().map((dir) => {
    const plain: Artifact[] = [];
    const bulk = new Map<string, Artifact[]>();
    for (const a of by.get(dir)!) {
      if (a.bulk && a.bulk !== a.path) append(bulk, a.bulk, a);
      else plain.push(a);
    }
    const trees = [...bulk.entries()]
      .sort(([a], [b]) => a.localeCompare(b))
      .map(([root, files]) => ({
        root,
        name: root.split("/").pop() ?? root,
        files,
        bytes: files.reduce((x, a) => x + (a.size ?? 0), 0),
      }));
    return { dir, files: plain, trees };
  });
}

/** A file's path inside its top-level directory. */
export const fileName = (a: Artifact): string => a.path.slice(topDir(a).length ? topDir(a).length + 1 : 0) || a.path;

export const artifactTypes = (list: Artifact[]): string[] => [...new Set(list.map((a) => a.type))].sort();

/** A table column: its heading, the cell text, and a class (fixed or per row, e.g. a health colour). */
export interface Col<T> {
  head: string;
  text: (row: T) => unknown;
  cls?: string | ((row: T) => string);
}
