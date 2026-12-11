// SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

import { describe, expect, it } from "vitest";
import type { Artifact, Decision, View } from "../types";
import { artifactsNaming, branchRelated, commonDir, decisionsNaming } from "./related";

const decision = (branch: string, detail: Record<string, unknown>): Decision => ({
  _t: 0,
  at: 0,
  kind: "k",
  reason: "",
  branch,
  detail,
});

describe("drawer relations", () => {
  const baseline = decision("integration", { request_ids: ["r1", "r2"] });
  const fork = decision("b03", { from_branch: "b01", parent_commit: "c1" });
  const other = decision("", { note: "r1 was slow" });

  it("finds the decisions that name a test or a commit, not those that only mention it in text", () => {
    expect(decisionsNaming([baseline, fork, other], "r1")).toEqual([baseline]);
    expect(decisionsNaming([baseline, fork, other], "c1")).toEqual([fork]);
  });

  it("finds the files a branch or test names by a whole path segment", () => {
    const art = (path: string) => ({ path, size: 1, mtime: 0, type: "log" }) as Artifact;
    const list = [art("MB-toolbox/outputs/r1/attempt-1/x.log"), art("MB-toolbox/outputs/r10/x.log")];
    expect(artifactsNaming(list, "r1")).toEqual([list[0]]);
  });

  it("gives a branch its tests, decisions, forks and merges, and commits", () => {
    const view = {
      tests: [{ branch: "b01" }, { branch: "b02" }],
      graph: {
        edges: [
          { source: "integration", target: "b01" },
          { source: "b02", target: "integration" },
        ],
      },
      summary: { commits: [{ branch: "b01" }, { branch: "b02" }] },
    } as unknown as View;
    const r = branchRelated("b01", view, [decision("b01", {}), fork]);
    expect([r.tests.length, r.decisions.length, r.edges.length, r.commits.length]).toEqual([1, 1, 1, 1]);
    expect(branchRelated("b01", { ...view, summary: { commits: null } } as unknown as View, []).commits).toEqual([]);
  });
});

describe("commonDir", () => {
  it("returns the shared directory, never a file name", () => {
    expect(commonDir(["MB-branches/b01/x.log", "MB-branches/b01/v0/y.json"])).toBe("MB-branches/b01/");
    expect(commonDir(["MB-branches/b01/x.log"])).toBe("MB-branches/b01/");
    expect(commonDir(["MB-manifest.json", "MB-logs/x"])).toBe("");
    expect(commonDir([])).toBe("");
  });
});
