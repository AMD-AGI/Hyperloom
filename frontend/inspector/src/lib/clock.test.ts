// SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

import { describe, expect, it } from "vitest";
import { sessionNow } from "./clock";
import type { Clock } from "./types";

const clock = (c: Partial<Clock>): Clock => ({
  mode: "replay",
  now: 100,
  start: 0,
  end: null,
  speed: 60,
  paused: false,
  ...c,
});

describe("sessionNow", () => {
  it("is wall time live or before the first view", () => {
    expect(sessionNow(null, 0, 500)).toBe(500);
    expect(sessionNow(clock({ mode: "live" }), 0, 500)).toBe(500);
  });
  it("advances a running replay by its speed", () => {
    expect(sessionNow(clock({}), 1000, 1002)).toBe(220);
  });
  it("holds a paused replay and stops at the end", () => {
    expect(sessionNow(clock({ paused: true }), 1000, 1002)).toBe(100);
    expect(sessionNow(clock({ end: 150 }), 1000, 1002)).toBe(150);
  });
});
