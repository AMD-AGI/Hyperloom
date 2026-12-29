// SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// The graph's nodes: the four roles that write the blackboard, on the top row, and one node per branch below them,
// the root branch (the integration line) first and each fork a row below the branch it forked from.

import { fmtDur, fmtTime } from "../format";
import { branchStatus, branchTone, type Tone } from "../health";
import type { Branch, Graph, Test, View, Writer } from "../types";
import type { LayoutNode } from "./layout";

export const writerId = (w: Writer): string => `writer:${w}`;
export const branchId = (b: string): string => `branch:${b}`;

export type NodePick = { kind: "writer"; writer: Writer } | { kind: "branch"; branch: string };

export interface RunNode extends LayoutNode {
  label: string;
  sub: string;
  tip: string;
  tone: Tone;
  pick: NodePick;
}

/** The integration line: the branch the run opened at its root. */
export const rootBranch = (graph: Graph): Branch | undefined => graph.branches.find((b) => b.origin === "root");

/** How many forks below the root each branch is; a branch whose fork the graph lacks sits right below the root. */
export function forkDepths(graph: Graph): Map<string, number> {
  const parent = new Map(graph.edges.filter((e) => e.kind === "fork").map((e) => [e.target, e.source]));
  const depth = new Map(graph.branches.filter((b) => b.origin === "root").map((b) => [b.branch, 0]));
  const of = (b: string, seen: Set<string>): number => {
    const known = depth.get(b);
    if (known != null) return known;
    const p = parent.get(b);
    const d = p == null || seen.has(p) ? 1 : of(p, seen.add(b)) + 1;
    depth.set(b, d);
    return d;
  };
  for (const b of graph.branches) of(b.branch, new Set());
  return depth;
}

const plural = (n: number, one: string): string => `${n} ${one}${n === 1 ? "" : "s"}`;

/** The tests *judge* judged. The blackboard admits the integrator's judgement only on the root branch's tests and the
 *  gate's only on every other branch's. */
export function judgedBy(judge: "gate" | "integrator", view: View): Test[] {
  const root = rootBranch(view.graph)?.branch;
  return view.tests.filter((t) => t.judged_at != null && (t.branch === root) === (judge === "integrator"));
}

/** What each writer has written: its line under the role's name. The toolbox requests and measures tests, the gate
 *  and the integrator judge them, and the scheduler keeps the decision log and calls the judge. */
export function writerFacts(writer: Writer, view: View, decisions: number): string {
  const judged = (judge: "gate" | "integrator") => judgedBy(judge, view).length;
  switch (writer) {
    case "scheduler":
      return `${plural(decisions, "decision")} · ${plural(view.judge_calls.length, "judge call")}`;
    case "toolbox":
      return `${plural(view.tests.length, "test")} · ${view.tests.filter((t) => t.measured_at != null).length} measured`;
    case "gate":
      return `${judged("gate")} judged`;
    case "integrator":
      return `${judged("integrator")} judged · ${plural(view.graph.edges.filter((e) => e.kind === "merge").length, "merge")}`;
  }
}

/** The time a quiet log is counted to: the page's running clock *now*, so it grows between views, or the view's
 *  clock where that is later. */
export const quietUntil = (view: View, now: number): number => Math.max(view.clock.now, now);

/** How long, at *now*, an open branch's specialist has written neither its process log nor its dsh session log. */
export const logQuiet = (b: Branch, now: number): string =>
  b.last_output_at == null ? "" : `log quiet for ${fmtDur(now - b.last_output_at)}`;

/** A branch node's line at *now*: how it stands (with the stop reason once stopped), how long its specialist's log
 *  has been quiet, its probations and its tests. */
export function branchLine(b: Branch, tests: Test[], now: number): string {
  const status = branchStatus(b);
  return [
    status === "stopped" ? `stopped: ${b.stop_reason ?? ""}` : status,
    logQuiet(b, now),
    b.probations ? plural(b.probations, "probation") : "",
    plural(tests.length, "test"),
  ]
    .filter(Boolean)
    .join(" · ");
}

function branchTip(b: Branch, tests: Test[], now: number): string {
  return [
    `${b.branch} (${b.origin})`,
    `opened ${fmtTime(b.opened_at)}`,
    b.stopped_at != null ? `stopped ${fmtTime(b.stopped_at)}: ${b.stop_reason ?? ""}` : "",
    b.crashed_out ? "its specialist gave up after crashing again and again" : "",
    logQuiet(b, now),
    b.probations ? `held through ${plural(b.probations, "stall")}` : "",
    `head ${b.head_commit}`,
    plural(tests.length, "test"),
  ]
    .filter(Boolean)
    .join("\n");
}

/** Every node of the graph, writers first; *decisions* is how many decisions have been released and *now* is the
 *  page's running clock. */
export function graphNodes(view: View, decisions: number, now: number): RunNode[] {
  const depth = forkDepths(view.graph);
  const at = quietUntil(view, now);
  const writers = view.graph.writers.map((w): RunNode => ({
    id: writerId(w),
    row: 0,
    label: w,
    sub: writerFacts(w, view, decisions),
    tip: `${w}: ${writerFacts(w, view, decisions)}`,
    tone: "idle",
    pick: { kind: "writer", writer: w },
  }));
  const branches = view.graph.branches.map((b): RunNode => {
    const tests = view.tests.filter((t) => t.branch === b.branch);
    return {
      id: branchId(b.branch),
      row: 1 + (depth.get(b.branch) ?? 1),
      label: b.branch,
      sub: branchLine(b, tests, at),
      tip: branchTip(b, tests, at),
      tone: branchTone(b),
      pick: { kind: "branch", branch: b.branch },
    };
  });
  return [...writers, ...branches];
}
