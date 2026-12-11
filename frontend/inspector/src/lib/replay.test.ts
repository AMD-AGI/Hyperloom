// SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

import { describe, expect, it } from "vitest";
import {
  atEnd,
  chapterAt,
  chapterAtPx,
  chapters,
  GAP,
  MIN_WIDTH,
  playAction,
  progress,
  seekTarget,
  segments,
  SPEEDS,
  speedOptions,
} from "./replay";
import type { Clock } from "./types";

const clock = (c: Partial<Clock>): Clock => ({
  mode: "replay",
  now: 150,
  start: 100,
  end: 200,
  speed: 60,
  paused: false,
  ...c,
});

describe("replay helpers", () => {
  it("adds a speed the CLI set that the list lacks", () => {
    expect(speedOptions(60)).toBe(SPEEDS);
    expect(speedOptions(2)).toEqual([1, 2, 5, 10, 30, 60, 120, 300, 600]);
  });
  it("pauses, resumes, and starts over from the end", () => {
    expect(playAction(clock({}), 150)).toEqual({ paused: true });
    expect(playAction(clock({ paused: true }), 150)).toEqual({ paused: false });
    expect(atEnd(clock({}), 200)).toBe(true);
    expect(playAction(clock({}), 200)).toEqual({ t: 100, paused: false });
    expect(playAction(clock({ paused: true }), 200)).toEqual({ t: 100, paused: false });
  });
  it("places now within the recording", () => {
    expect(progress(clock({}), 150)).toBe(0.5);
    expect(progress(clock({}), 250)).toBe(1);
    expect(progress(clock({ end: null }), 150)).toBe(0);
  });
  it("splits the recording into chapters, with an unnamed lead-in", () => {
    const chs = chapters(clock({}), [
      { phase: "prelude", start: 125, end: 175 },
      { phase: "explore", start: 175, end: null },
    ]);
    expect(chs.map((c) => [c.phase, c.start, c.end, c.from, c.to])).toEqual([
      ["", 100, 125, 0, 0.25],
      ["prelude", 125, 175, 0.25, 0.75],
      ["explore", 175, 200, 0.75, 1],
    ]);
  });
  it("clamps chapters to the recording and drops empty ones", () => {
    const chs = chapters(clock({}), [
      { phase: "prelude", start: 50, end: 150 },
      { phase: "explore", start: 150, end: 250 },
      { phase: "close", start: 250, end: null },
    ]);
    expect(chs.map((c) => [c.phase, c.start, c.end])).toEqual([
      ["prelude", 100, 150],
      ["explore", 150, 200],
    ]);
  });
  it("is one unnamed chapter without phases, and none without a range", () => {
    expect(chapters(clock({}), []).map((c) => [c.phase, c.from, c.to])).toEqual([["", 0, 1]]);
    expect(chapters(clock({ end: null }), [])).toEqual([]);
  });
  it("finds the chapter under a position", () => {
    const chs = chapters(clock({}), [{ phase: "prelude", start: 150, end: null }]);
    expect(chapterAt(chs, 0.2)?.phase).toBe("");
    expect(chapterAt(chs, 0.5)?.phase).toBe("prelude");
    expect(chapterAt(chs, 1)?.phase).toBe("prelude");
    expect(chapterAt([], 0.5)).toBeUndefined();
  });
});

describe("chapter segments", () => {
  // 1000 px over 100 s: prelude 0-50 s, a 0.2 s final, then close; no lead-in.
  const chs = chapters(clock({ start: 0, end: 100 }), [
    { phase: "prelude", start: 0, end: 50 },
    { phase: "final", start: 50, end: 50.2 },
    { phase: "close", start: 50.2, end: null },
  ]);
  const px = 1000;

  it("draws chapters at their place, less the gap after each but the last", () => {
    const segs = segments(chs, px);
    expect(segs[0]).toEqual({ left: 0, width: 500 - GAP, widened: false });
    expect(segs[2].left).toBeCloseTo(502);
    expect(segs[2].width).toBeCloseTo(498);
  });
  it("widens a chapter too short to see, centred on its midpoint, leaving the others", () => {
    const s = segments(chs, px)[1];
    expect(s.widened).toBe(true);
    expect(s.width).toBe(MIN_WIDTH);
    expect(s.left + s.width / 2).toBeCloseTo(501);
  });
  it("keeps widened chapters on the scrubber and off each other", () => {
    // A 1.5 s final then a 0.1 s close at the very end, as when a run stops right after close starts.
    const edge = chapters(clock({ start: 0, end: 1000 }), [
      { phase: "final", start: 998.4, end: 999.9 },
      { phase: "close", start: 999.9, end: null },
    ]);
    const [, final, close] = segments(edge, px);
    expect(close.left).toBe(px - MIN_WIDTH);
    expect(final.left).toBe(close.left - GAP - MIN_WIDTH);
    expect(chapterAtPx(edge, close.left + 1, px)?.phase).toBe("close");
    expect(chapterAtPx(edge, final.left + 1, px)?.phase).toBe("final");
  });
  it("finds the chapter under a pixel, the widened one over its neighbours", () => {
    expect(chapterAtPx(chs, 200, px)?.phase).toBe("prelude");
    expect(chapterAtPx(chs, 499, px)?.phase).toBe("final");
    expect(chapterAtPx(chs, 503, px)?.phase).toBe("final");
    expect(chapterAtPx(chs, 700, px)?.phase).toBe("close");
  });
  it("seeks a click to the chapter start, a drag or a key to the exact time", () => {
    expect(seekTarget(chs, 73.4, { x: 700, px })).toBe(50.2);
    expect(seekTarget(chs, 50.1, { x: 501, px })).toBe(50);
    expect(seekTarget(chs, 73.4, null)).toBe(73.4);
    expect(seekTarget([], 73.4, { x: 700, px })).toBe(73.4);
  });
});
