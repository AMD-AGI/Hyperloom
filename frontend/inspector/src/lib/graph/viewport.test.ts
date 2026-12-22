// SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

import { describe, expect, it } from "vitest";
import { NH, NW } from "./layout";
import { bounds, viewerMoved } from "./viewport";

describe("bounds", () => {
  it("holds every node whole", () => {
    expect(bounds({ a: { x: 100, y: 40 }, b: { x: 400, y: 240 } })).toEqual({
      x: 100 - NW / 2,
      y: 40 - NH / 2,
      width: 300 + NW,
      height: 200 + NH,
    });
  });
});

describe("viewerMoved", () => {
  const from = { x: 10, y: 20, zoom: 1.5 };
  const event = {} as MouseEvent;
  it("is a pan or a zoom by the viewer", () => {
    expect(viewerMoved(event, from, { ...from, y: 24 })).toBe(true);
    expect(viewerMoved(event, from, { ...from, zoom: 1.6 })).toBe(true);
  });
  it("is neither the page's own move nor a click that slips a pixel", () => {
    expect(viewerMoved(null, from, { x: 0, y: 0, zoom: 1 })).toBe(false);
    expect(viewerMoved(event, from, { ...from, x: 11 })).toBe(false);
  });
});
