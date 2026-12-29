// SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

import { describe, expect, it } from "vitest";
import type { Branch, TestBar, Timeline } from "../types";
import {
  activityPoints,
  axisTicks,
  barSpans,
  fitRange,
  GAP_PX,
  idleGaps,
  LABEL,
  lanes,
  MIN_SPAN,
  niceTicks,
  TICK_PX,
  tlScale,
  zoomAbout,
  type Range,
} from "./scale";

const tl = (over: Partial<Timeline> = {}): Timeline => ({ bars: [], bands: [], ...over });
const live = { mode: "live", now: 0, start: null, end: null, speed: 1, paused: false } as const;
const bar = (start: number, end = start, over: Partial<TestBar> = {}): TestBar => ({
  request_id: "r",
  branch: "b",
  queued: start,
  start,
  end,
  health: "ok",
  ...over,
});

describe("fitRange", () => {
  it("uses the recording in replay and first activity to now live, with headroom", () => {
    const t = tl({ bars: [bar(500)], bands: [{ phase: "prelude", start: 400, end: null }] });
    expect(fitRange({ ...live, mode: "replay", start: 100, end: 900 }, t, null, 5000)).toEqual({ t0: 100, t1: 900 });
    expect(fitRange(live, t, null, 5000)).toEqual({ t0: 400, t1: 5046 });
    expect(fitRange(live, tl(), null, 5000)).toEqual({ t0: 1400, t1: 5036 });
    expect(fitRange(live, t, null, 410)).toEqual({ t0: 400, t1: 460 });
    // A long run: 5 minutes of headroom, not 1% of the weeks.
    expect(fitRange(live, t, null, 400 + 22 * 86400)).toEqual({ t0: 400, t1: 400 + 22 * 86400 + 300 });
  });

  it("ends a run that has ended at its end, not now", () => {
    const t = tl({ bars: [bar(500)], bands: [{ phase: "prelude", start: 400, end: null }] });
    expect(fitRange(live, t, 2000, 400 + 22 * 86400)).toEqual({ t0: 400, t1: 2000 });
    expect(fitRange(live, tl({ bands: t.bands }), 420, 5000)).toEqual({ t0: 400, t1: 460 });
  });

  it("runs past the run's end to a bar that ends later, such as a test requested after it", () => {
    const t = tl({ bars: [bar(500), bar(2500, 3000, { health: "in_flight" })] });
    expect(fitRange(live, t, 2000, 3001)).toEqual({ t0: 500, t1: 3000 });
  });
});

describe("idleGaps", () => {
  it("finds stretches above max(300 s, 3% of the range), padded", () => {
    const gaps = idleGaps([100, 200, 5000, 5100], [], 0, 6000, 6000);
    expect(gaps).toEqual([
      { a: 320, b: 4880 },
      { a: 5145, b: 5955 },
    ]);
  });
  it("ignores points outside the range and short pauses", () => {
    expect(idleGaps([-5000, 50, 250, 99999], [], 0, 300, 300)).toEqual([]);
  });
  it("counts now as activity", () => {
    expect(idleGaps([], [], 0, 10000, 2000).map((g) => [Math.round(g.a), Math.round(g.b)])).toEqual([
      [100, 1900],
      [2120, 9880],
    ]);
  });
  it("counts a replay clock before a zoomed range as its start, so the range keeps its ticks", () => {
    const r = { t0: 648, t1: 2568 };
    const W = 1000;
    const gaps = idleGaps([0, 50, 100], [], r.t0, r.t1, 100);
    const sc = tlScale(r.t0, r.t1, W, gaps);
    const ticks = axisTicks(r, W, sc);
    expect(ticks.map((t) => Math.round(sc.X(t))).filter((x) => x >= LABEL && x <= W)).toHaveLength(ticks.length);
    expect(sc.X(r.t0)).toBe(LABEL);
    expect(gaps.every((g) => g.a > r.t0 && g.b < r.t1)).toBe(true);
  });

  const foldsOf = (bars: TestBar[], t1: number, now = t1) =>
    idleGaps(activityPoints(tl({ bars }), []), bars, 0, t1, now).map((g) => [g.a, g.b]);
  it("folds the time between tests, never a measured test's wait or run", () => {
    expect(foldsOf([bar(400, 1000, { queued: 0 }), bar(2000, 3000)], 3000)).toEqual([[1050, 1950]]);
  });
  it("folds no part of a test in flight, up to now", () => {
    expect(foldsOf([bar(0, 1000, { health: "in_flight" })], 3000, 2000)).toEqual([[2050, 2950]]);
  });
  it("folds the downtime a withdrawn test spans, unless another test runs in it", () => {
    const killed = bar(0, 4000, { health: "withdrawn" });
    expect(foldsOf([killed], 4000)).toEqual([[120, 3880]]);
    expect(foldsOf([killed, bar(0, 3000)], 4000)).toEqual([[3050, 3950]]);
  });
});

describe("tlScale", () => {
  const gaps = [{ a: 1000, b: 9000 }];
  it("maps linearly without gaps", () => {
    const sc = tlScale(0, 1000, LABEL + 8 + 1000);
    expect(sc.X(0)).toBe(LABEL);
    expect(sc.X(500)).toBe(LABEL + 500);
    expect(sc.T(LABEL + 250)).toBe(250);
  });
  it("gives each gap GAP_PX and round-trips", () => {
    const sc = tlScale(0, 10000, LABEL + 8 + 2000 + GAP_PX, gaps);
    expect(sc.active).toBe(2000);
    expect(sc.X(1000)).toBe(LABEL + 1000);
    expect(sc.X(9000)).toBe(LABEL + 1000 + GAP_PX);
    expect(sc.X(5000)).toBe(LABEL + 1000 + GAP_PX / 2);
    for (const t of [0, 400, 1000, 3000, 9000, 9500, 10000]) expect(sc.T(sc.X(t))).toBeCloseTo(t, 6);
  });
  it("drops gaps that would take more than half the width", () => {
    const many = Array.from({ length: 20 }, (_, i) => ({ a: i * 100 + 10, b: i * 100 + 90 }));
    expect(tlScale(0, 2000, LABEL + 8 + 400, many).gaps).toEqual([]);
  });
  it("extrapolates past the range end", () => {
    const sc = tlScale(0, 1000, LABEL + 8 + 1000);
    expect(sc.X(1100)).toBe(LABEL + 1100);
  });
});

describe("ticks", () => {
  it("picks a round step", () => {
    expect(niceTicks(0, 3600, 4)).toEqual([0, 900, 1800, 2700, 3600]);
    expect(niceTicks(95, 160, 2)).toEqual([120]);
  });
  it("labels the start of each stretch, skips gaps and crowding", () => {
    const r = { t0: 10, t1: 10000 };
    const sc = tlScale(r.t0, r.t1, 1000, [{ a: 1000, b: 9000 }]);
    const ticks = axisTicks(r, 1000, sc);
    expect(ticks[0]).toBe(10);
    expect(ticks).toContain(9000);
    expect(ticks.some((t) => t > 1000 && t < 9000)).toBe(false);
    ticks.slice(1).forEach((t, i) => expect(sc.X(t) - sc.X(ticks[i])).toBeGreaterThanOrEqual(TICK_PX));
  });
});

describe("lanes", () => {
  const branch = (name: string, origin: Branch["origin"], opened_at: number) => ({ branch: name, origin, opened_at });
  it("puts the root branch first, then the others as they opened", () => {
    const branches = [branch("b02", "open", 5), branch("b03", "split", 2), branch("integration", "root", 9)];
    expect(lanes([...branches, branch("b01", "open", 5)] as Branch[])).toEqual(["integration", "b03", "b01", "b02"]);
  });
});

describe("helpers", () => {
  it("collects activity, sorted", () => {
    const t = tl({ bars: [bar(5, 9, { queued: 2 })], bands: [{ phase: "explore", start: 3, end: null }] });
    expect(activityPoints(t, [4, 1])).toEqual([1, 2, 3, 4, 5, 9]);
  });
  it("draws a measured test's wait apart from its run, and grows only a test in flight", () => {
    expect(barSpans(bar(50, 80, { queued: 10 }), 999)).toEqual({ wait: { t0: 10, t1: 50 }, run: { t0: 50, t1: 80 } });
    expect(barSpans(bar(10, 40, { health: "in_flight" }), 99)).toEqual({ wait: null, run: { t0: 10, t1: 99 } });
    expect(barSpans(bar(10, 40, { health: "unfinished" }), 99)).toEqual({ wait: null, run: { t0: 10, t1: 40 } });
  });
  it("zooms about a point and keeps a minimum span", () => {
    expect(zoomAbout({ t0: 0, t1: 100 }, 25, 0.5, 1000)).toEqual({ t0: 12.5, t1: 62.5 });
    const z = zoomAbout({ t0: 0, t1: 30 }, 15, 0.1, 1000)!;
    expect(z.t1 - z.t0).toBe(MIN_SPAN);
  });
  it("zooms out no further than the fit, however many wheel steps", () => {
    let r: Range | null = { t0: 400, t1: 450 };
    for (let i = 0; i < 100 && r; i++) r = zoomAbout(r, 420, 1.25, 1000);
    expect(r).toBeNull();
    expect(zoomAbout({ t0: 0, t1: 900 }, 450, 1.25, 1000)).toBeNull();
    expect(zoomAbout({ t0: 0, t1: 30 }, 15, 0.5, 10)).toBeNull();
  });
});
