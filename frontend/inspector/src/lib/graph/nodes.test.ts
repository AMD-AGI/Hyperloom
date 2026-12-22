// SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

import { describe, expect, it } from "vitest";
import type { Branch, BranchEdge, Test, View } from "../types";
import { branchLine, forkDepths, graphNodes, writerFacts } from "./nodes";

const branch = (name: string, over: Partial<Branch> = {}): Branch => ({
  branch: name,
  origin: "open",
  opened_at: 0,
  stopped_at: null,
  stop_reason: null,
  crashed_out: false,
  probations: 0,
  head_commit: "c0",
  last_output_at: null,
  ...over,
});
const fork = (source: string, target: string): BranchEdge => ({ source, target, kind: "fork", commit: "c", at: 0 });
const test = (branch: string, over: Partial<Test> = {}) =>
  ({ branch, judged_at: null, measured_at: 1, ...over }) as Test;

const view = {
  clock: { now: 100 },
  tests: [test("integration", { judged_at: 2 }), test("b01", { judged_at: 2 }), test("b01"), test("b03")],
  judge_calls: [{ call_id: 0, at: 0, failed: false }],
  graph: {
    writers: ["scheduler", "gate", "integrator", "toolbox"],
    branches: [
      branch("b03", { origin: "split" }),
      branch("integration", { origin: "root" }),
      branch("b01", { stopped_at: 9, stop_reason: "no progress", probations: 2 }),
    ],
    edges: [fork("integration", "b01"), fork("b01", "b03"), { ...fork("b01", "integration"), kind: "merge" }],
  },
} as unknown as View;

describe("graph nodes", () => {
  it("puts the writers on top, the root below them and each fork a row below its source", () => {
    expect(Object.fromEntries(forkDepths(view.graph))).toEqual({ integration: 0, b01: 1, b03: 2 });
    const rows = Object.fromEntries(graphNodes(view, 0, 100).map((n) => [n.id, n.row]));
    expect(rows).toMatchObject({ "writer:gate": 0, "branch:integration": 1, "branch:b01": 2, "branch:b03": 3 });
  });
  it("shows a branch's stop reason, probations and tests", () => {
    expect(branchLine(view.graph.branches[2], view.tests.slice(1, 3), 100)).toBe(
      "stopped: no progress · 2 probations · 2 tests",
    );
    expect(branchLine(branch("b04", { last_output_at: 20 }), [], 395)).toBe("open · log quiet for 6m15s · 0 tests");
    expect(branchLine(branch("b05", { stopped_at: 1, crashed_out: true }), [], 100)).toBe("crashed out · 0 tests");
  });
  it("counts a quiet log to the page's running clock, or to the view's clock where that is later", () => {
    const quiet = { ...view, graph: { ...view.graph, branches: [branch("b04", { last_output_at: 20 })] } } as View;
    const line = (now: number) => graphNodes(quiet, 0, now).find((n) => n.id === "branch:b04")?.sub;
    expect(line(395)).toBe("open · log quiet for 6m15s · 0 tests");
    expect(line(50)).toBe("open · log quiet for 1m20s · 0 tests");
  });
  it("counts what each writer wrote: judgements on the root are the integrator's, the others the gate's", () => {
    expect(writerFacts("gate", view, 3)).toBe("1 judged");
    expect(writerFacts("integrator", view, 3)).toBe("1 judged · 1 merge");
    expect(writerFacts("toolbox", view, 3)).toBe("4 tests · 4 measured");
    expect(writerFacts("scheduler", view, 3)).toBe("3 decisions · 1 judge call");
  });
});
