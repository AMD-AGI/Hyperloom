// SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

import { describe, expect, it } from "vitest";
import type { BranchEdge } from "../types";
import { pairEdges, strokeWidth } from "./edges";

const edge = (source: string, target: string, kind: BranchEdge["kind"], commit: string): BranchEdge => ({
  source,
  target,
  kind,
  commit,
  at: 0,
});

describe("pairEdges", () => {
  it("draws one edge per pair and kind, and bends a pair that runs both ways", () => {
    const out = pairEdges([
      edge("integration", "b01", "fork", "c0"),
      edge("b01", "integration", "merge", "c1"),
      edge("b01", "integration", "merge", "c2"),
      edge("b01", "b03", "fork", "c1"),
    ]);
    expect(out.map((e) => [e.source, e.target, e.label, e.back])).toEqual([
      ["branch:integration", "branch:b01", "fork", true],
      ["branch:b01", "branch:integration", "merge ×2", true],
      ["branch:b01", "branch:b03", "fork", false],
    ]);
    expect(out[1].commits).toEqual(["c1", "c2"]);
  });
});

describe("strokeWidth", () => {
  it("grows with the count, within bounds", () => {
    expect(strokeWidth(1)).toBe(1);
    expect(strokeWidth(1e6)).toBe(5);
  });
});
