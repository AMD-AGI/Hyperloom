// SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

import { describe, expect, it } from "vitest";
import {
  clip,
  curve,
  FORCE_H,
  forceLayout,
  layered,
  layeredHeight,
  lerpPositions,
  NH,
  NW,
  placeLabels,
  type Positions,
} from "./layout";

const nodes = [
  { id: "writer:scheduler", row: 0 },
  { id: "writer:gate", row: 0 },
  { id: "branch:integration", row: 1 },
  { id: "branch:b01", row: 2 },
  { id: "branch:b02", row: 2 },
  { id: "branch:b03", row: 3 },
];
/** The pairs of node boxes that overlap. */
function overlappingPairs(positions: Positions): number {
  const p = Object.values(positions);
  let pairs = 0;
  for (let i = 0; i < p.length; i++)
    for (let j = i + 1; j < p.length; j++)
      if (Math.abs(p[i].x - p[j].x) < NW && Math.abs(p[i].y - p[j].y) < NH) pairs++;
  return pairs;
}

const edges = [
  { source: "branch:integration", target: "branch:b01" },
  { source: "branch:integration", target: "branch:b02" },
  { source: "branch:b01", target: "branch:b03" },
];

describe("layered", () => {
  it("puts each row of nodes on its own line, sorted by id", () => {
    const p = layered(nodes, 1000);
    expect(p["writer:gate"].y).toBe(40);
    expect(p["writer:gate"].y).toBe(p["writer:scheduler"].y);
    expect(p["writer:gate"].x).toBeLessThan(p["writer:scheduler"].x);
    expect(p["branch:integration"].y).toBe(140);
    expect(p["branch:b01"].y).toBe(240);
    expect(p["branch:b03"].y).toBe(340);
    expect(layeredHeight(nodes, 1000)).toBe(40 + 4 * 100 + 20);
  });

  it("wraps a row that doesn't fit the width", () => {
    const many = Array.from({ length: 5 }, (_, i) => ({ id: `branch:${i}`, row: 2 }));
    const p = layered(many, 450);
    expect(new Set(Object.values(p).map((q) => q.y)).size).toBe(3);
    expect(p["branch:2"].y).toBe(40 + NH + 10);
    expect(p["branch:4"].y).toBe(40 + 2 * (NH + 10));
    expect(layeredHeight(many, 450)).toBe(40 + 2 * (NH + 10) + 100 + 20);
  });

  it("starts the next row below a wrapped row's last line", () => {
    const fork = Array.from({ length: 13 }, (_, i) => ({ id: `branch:b${String(i).padStart(2, "0")}`, row: 2 }));
    const below = [
      { id: "branch:c01", row: 3 },
      { id: "branch:c02", row: 3 },
    ];
    const graph = [{ id: "branch:integration", row: 1 }, ...fork, ...below];
    expect(overlappingPairs(layered(graph, 1100))).toBe(0);
  });
});

describe("forceLayout", () => {
  it("is deterministic and stays inside the box", () => {
    const a = forceLayout(nodes, edges, {}, 900);
    expect(forceLayout(nodes, edges, {}, 900)).toEqual(a);
    for (const q of Object.values(a)) {
      expect(q.x).toBeGreaterThanOrEqual(NW / 2);
      expect(q.x).toBeLessThanOrEqual(900 - NW / 2);
      expect(q.y).toBeGreaterThanOrEqual(NH);
      expect(q.y).toBeLessThanOrEqual(FORCE_H - NH);
    }
  });

  it("keeps nodes from overlapping", () => {
    const crowd = Array.from({ length: 14 }, (_, i) => ({ id: `n${i}`, row: i < 3 ? 0 : 2 }));
    expect(overlappingPairs(forceLayout(crowd, [], {}, 1100))).toBe(0);
  });

  it("keeps placed nodes pinned and only places new ones", () => {
    const first = forceLayout(nodes.slice(0, 5), edges, {}, 900);
    const next = forceLayout(nodes, edges, first, 900);
    for (const [id, q] of Object.entries(first)) expect(next[id]).toEqual(q);
    expect(next["branch:b03"]).toBeDefined();
  });
});

describe("lerpPositions", () => {
  it("runs from a to b, placing new nodes at their target", () => {
    const a = { n: { x: 0, y: 0 } };
    const b = { n: { x: 100, y: 50 }, m: { x: 7, y: 8 } };
    expect(lerpPositions(a, b, 0).n).toEqual({ x: 0, y: 0 });
    expect(lerpPositions(a, b, 1)).toEqual(b);
    expect(lerpPositions(a, b, 0.5).n.x).toBeGreaterThan(50);
    expect(lerpPositions(a, b, 0.3).m).toEqual({ x: 7, y: 8 });
  });
});

describe("clip", () => {
  it("stops on the node's border", () => {
    expect(clip({ x: 0, y: 0 }, { x: 500, y: 0 })).toEqual({ x: NW / 2 + 2, y: 0 });
    expect(clip({ x: 0, y: 0 }, { x: 0, y: -500 })).toEqual({ x: 0, y: -(NH / 2 + 2) });
  });
});

describe("curve and placeLabels", () => {
  it("bends two-way pairs further, to the left of travel", () => {
    const one = curve({ x: 0, y: 0 }, { x: 400, y: 0 }, false);
    const two = curve({ x: 0, y: 0 }, { x: 400, y: 0 }, true);
    expect(one.control).toEqual({ x: 200, y: 12 });
    expect(two.control.y).toBe(28);
    expect(one.start.x).toBeCloseTo(NW / 2 + 2, 0);
  });

  it("falls back along the curve, then to shorter text, then to nothing", () => {
    const c = curve({ x: 0, y: 0 }, { x: 600, y: 0 }, false);
    const [first, second, third] = placeLabels(
      [
        { x: 0, y: 0 },
        { x: 600, y: 0 },
      ],
      [
        { curve: c, texts: ["a long label here", "×3"] },
        { curve: c, texts: ["a long label here", "×3"] },
        { curve: c, texts: ["x".repeat(200)] },
      ],
    );
    expect(first).toMatchObject({ x: 300, text: "a long label here" });
    expect(second!.x).not.toBe(300);
    expect(third).toBeNull();
  });
});
