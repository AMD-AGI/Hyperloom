// SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

import { describe, expect, it } from "vitest";
import type { Artifact, Claim, Decision, Test } from "../types";
import {
  claimRows,
  decisionRows,
  fileName,
  filterArtifacts,
  groupArtifacts,
  jsonlKeys,
  MAX_ROWS,
  testRows,
} from "./rows";

const test = (request_id: string, branch: string, requested_at: number) =>
  ({ request_id, branch, requested_at }) as Test;
const decision = (at: number, branch = ""): Decision => ({ _t: at, at, kind: "k", reason: "", branch, detail: {} });
const art = (path: string, extra: Partial<Artifact> = {}): Artifact => ({
  path,
  size: 10,
  mtime: 0,
  type: "log",
  ...extra,
});

describe("rows", () => {
  it("orders tests newest first and filters them to a branch", () => {
    const tests = [test("a", "integration", 1), test("b", "b01", 2), test("c", "b01", 3)];
    expect(testRows(tests, null).map((t) => t.request_id)).toEqual(["c", "b", "a"]);
    expect(testRows(tests, "integration").map((t) => t.request_id)).toEqual(["a"]);
  });

  it("filters decisions to a branch and caps them newest first", () => {
    const rows = [decision(1, "b01"), decision(2), decision(3, "b01")];
    expect(decisionRows(rows, "b01").map((d) => d.at)).toEqual([3, 1]);
    const many = Array.from({ length: MAX_ROWS + 5 }, (_, i) => decision(i));
    const shown = decisionRows(many, null);
    expect(shown.length).toBe(MAX_ROWS);
    expect(shown[0].at).toBe(MAX_ROWS + 4);
  });

  it("filters claims to their holder", () => {
    const claims = [
      { holder: "b01", acquired_at: 1 },
      { holder: "b02", acquired_at: 2 },
    ] as Claim[];
    expect(claimRows(claims, "b02")).toEqual([claims[1]]);
    expect(claimRows(claims, null)).toEqual([claims[1], claims[0]]);
  });

  it("collects the first keys of a JSONL page", () => {
    expect(
      jsonlKeys(
        [
          { a: 1, b: 2 },
          { c: 3, a: 4 },
        ],
        2,
      ),
    ).toEqual(["a", "b"]);
  });
});

describe("artifact tree", () => {
  const list = [
    art("MB-manifest.json", { type: "json" }),
    art("MB-logs/b01.log"),
    art("MB-branches/b01/tree/a.py", { bulk: "MB-branches/b01/tree", size: 5 }),
    art("MB-branches/b01/tree/b.py", { bulk: "MB-branches/b01/tree", size: 7 }),
    art("MB-repo", { type: "repository", size: null, bulk: "MB-repo" }),
    art("MB-toolbox/outputs/r1/attempt-1/result.json", { type: "json" }),
  ];

  it("groups by top-level directory, collapsing large subtrees but not a repository", () => {
    const g = groupArtifacts(list);
    expect(g.map((d) => [d.dir, d.files.length, d.trees.length])).toEqual([
      ["", 2, 0],
      ["MB-branches", 0, 1],
      ["MB-logs", 1, 0],
      ["MB-toolbox", 1, 0],
    ]);
    expect(g[0].files.map((a) => a.type)).toEqual(["json", "repository"]);
    expect(g[1].trees[0]).toEqual({ root: "MB-branches/b01/tree", name: "tree", files: [list[2], list[3]], bytes: 12 });
    expect(fileName(list[1])).toBe("b01.log");
    expect(fileName(list[0])).toBe("MB-manifest.json");
  });

  it("keeps each group's and each collapsed tree's files in listing order", () => {
    const tree = { bulk: "MB-branches/b01/tree" };
    const many = ["c", "a", "b"].flatMap((n) => [art(`MB-logs/${n}.log`), art(`MB-branches/b01/tree/${n}.py`, tree)]);
    const [branches, logs] = groupArtifacts(many);
    expect(logs.files).toEqual(many.filter((a) => a.path.endsWith(".log")));
    expect(branches.trees[0].files).toEqual(many.filter((a) => a.path.endsWith(".py")));
  });

  it("narrows by search, type, and the branch or test a path names", () => {
    const all = { q: "", type: "", naming: null };
    expect(filterArtifacts(list, { ...all, q: "B01.LOG" })).toEqual([list[1]]);
    expect(filterArtifacts(list, { ...all, type: "repository" })).toEqual([list[4]]);
    expect(filterArtifacts(list, { ...all, naming: "b01" })).toEqual([list[2], list[3]]);
    expect(filterArtifacts(list, { ...all, naming: "r1" })).toEqual([list[5]]);
  });
});
