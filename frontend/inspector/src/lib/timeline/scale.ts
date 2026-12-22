// SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Timeline geometry: the default range, idle-gap compression, the piecewise time <-> x scale, axis ticks and the lane
// order. Pure functions, so the view can recompute them every animation frame while a zoom springs.

import type { Branch, Clock, TestBar, Timeline } from "../types";

export const LANE = 22;
export const AXIS = 22;
export const RES = 60;
export const LABEL = 130;
export const GAP_PX = 28;
export const GAP_MIN = 300;
/** Narrowest zoom, in seconds. */
export const MIN_SPAN = 20;
/** Least room between axis ticks: a label such as `13:02:06 UTC` is about 70 px wide at the axis's 10 px. */
export const TICK_PX = 80;

export interface Range {
  t0: number;
  t1: number;
}
export interface Gap {
  a: number;
  b: number;
}
export interface Scale {
  X: (t: number) => number;
  T: (x: number) => number;
  gaps: Gap[];
  /** Seconds of the range outside the gaps. */
  active: number;
}

/**
 * The whole run, at least a minute: the recording in replay; live, the first bar or phase to now, or, once the run has
 * ended (*endedAt*), to its end or the last bar's end if later (a test requested after the end). While it runs, the
 * end leaves 1% headroom (at least 2 s), so the now line and running bars stay inside while *now* is a second behind;
 * at most 5 minutes, for a long run.
 */
export function fitRange(clock: Clock, tl: Timeline, endedAt: number | null, now: number): Range {
  const ts = [...tl.bars.map((b) => b.queued), ...tl.bands.map((p) => p.start)];
  const replay = clock.mode === "replay";
  const start = replay && clock.start != null ? clock.start : ts.length ? Math.min(...ts) : now - 3600;
  const live =
    endedAt != null
      ? Math.max(endedAt, ...tl.bars.map((b) => b.end))
      : now + Math.min(300, Math.max(2, (now - start) * 0.01));
  const end = replay && clock.end != null ? clock.end : live;
  return { t0: start, t1: Math.max(end, start + 60) };
}

/** Every time something happened, sorted; the idle gaps lie between them. */
export function activityPoints(tl: Timeline, decisions: number[]): number[] {
  return [...tl.bars.flatMap((b) => [b.queued, b.start, b.end]), ...tl.bands.map((p) => p.start), ...decisions].sort(
    (a, b) => a - b,
  );
}

/**
 * Idle spans in [t0, t1]: stretches longer than max(GAP_MIN, 3% of the range) with no activity and no test under way,
 * such as the downtime between two legs of a run. A test is under way from its request, since its builds are made while
 * it waits, to its end. A withdrawn test's bar keeps no stretch open: a test in flight when a run is killed is withdrawn
 * only once the session is resumed, so its bar spans the downtime. *points* must be sorted; the range ends and *now*,
 * held inside the range, count as activity.
 */
export function idleGaps(points: number[], bars: TestBar[], t0: number, t1: number, now: number): Gap[] {
  const inside = points.filter((t) => t >= t0 && t <= t1);
  const pts = [t0, t1, Math.min(Math.max(now, t0), t1), ...inside].sort((a, b) => a - b);
  const min = Math.max(GAP_MIN, (t1 - t0) * 0.03);
  const tests = bars.filter((b) => b.health !== "withdrawn").map((b) => ({ a: b.queued, b: barSpans(b, now).run.t1 }));
  const out: Gap[] = [];
  for (let i = 1; i < pts.length; i++) {
    const d = pts[i] - pts[i - 1];
    const pad = Math.min(120, d * 0.05);
    const testing = () => tests.some((t) => t.a < pts[i] && t.b > pts[i - 1]);
    if (d > min && !testing()) out.push({ a: pts[i - 1] + pad, b: pts[i] - pad });
  }
  return out;
}

/** Piecewise time <-> x map: each gap gets GAP_PX, active time shares the rest linearly. Too many gaps: none. */
export function tlScale(t0: number, t1: number, W: number, gaps: Gap[] = []): Scale {
  const px = W - LABEL - 8;
  if (gaps.length * GAP_PX > px / 2) gaps = [];
  const active = Math.max(1, t1 - t0 - gaps.reduce((a, g) => a + g.b - g.a, 0));
  const k = (px - gaps.length * GAP_PX) / active;
  const X = (t: number): number => {
    let x = LABEL;
    let prev = t0;
    for (const g of gaps) {
      if (t <= g.a) break;
      if (t < g.b) return x + (g.a - prev) * k + ((t - g.a) / (g.b - g.a)) * GAP_PX;
      x += (g.a - prev) * k + GAP_PX;
      prev = g.b;
    }
    return x + (t - prev) * k;
  };
  const T = (x: number): number => {
    let at = LABEL;
    let prev = t0;
    for (const g of gaps) {
      const xa = at + (g.a - prev) * k;
      if (x <= xa) break;
      if (x < xa + GAP_PX) return g.a + ((x - xa) / GAP_PX) * (g.b - g.a);
      at = xa + GAP_PX;
      prev = g.b;
    }
    return prev + (x - at) / k;
  };
  return { X, T, gaps, active };
}

const STEPS = [1, 5, 10, 30, 60, 300, 600, 900, 1800, 3600, 7200, 14400, 43200, 86400];

/** Round times in [t0, t1], about *n* of them over *active* seconds. */
export function niceTicks(t0: number, t1: number, n: number, active = t1 - t0): number[] {
  const span = active / n;
  const step = STEPS.find((x) => x >= span) ?? 86400;
  const out: number[] = [];
  for (let t = Math.ceil(t0 / step) * step; t <= t1; t += step) out.push(t);
  return out;
}

/** Axis ticks: the start of each active stretch, then round times where they fit, none inside a gap, at least TICK_PX
 *  apart. */
export function axisTicks(r: Range, W: number, sc: Scale): number[] {
  const n = Math.max(2, Math.floor((W - LABEL) / 90));
  const kept: number[] = [];
  for (const t of [r.t0, ...sc.gaps.map((g) => g.b), ...niceTicks(r.t0, r.t1, n, sc.active)]) {
    const inGap = sc.gaps.some((g) => t > g.a && t < g.b);
    if (!inGap && kept.every((k) => Math.abs(sc.X(t) - sc.X(k)) >= TICK_PX)) kept.push(t);
  }
  return kept.sort((a, b) => a - b);
}

/**
 * A test's bar at *now*: the wait from its request to its run (null when the bar has none to show) and its run. A test
 * in flight runs to the clock of the last view and on to *now*, so it grows between views; every other bar ends where
 * the server put its end, the run's end for a test the run left unfinished.
 */
export function barSpans(b: TestBar, now: number): { wait: Range | null; run: Range } {
  const end = b.health === "in_flight" ? Math.max(b.end, now) : b.end;
  return { wait: b.start > b.queued ? { t0: b.queued, t1: b.start } : null, run: { t0: b.start, t1: end } };
}

/** Lanes, one per branch: the root branch first, then by when they opened, then by name. */
export function lanes(branches: Branch[]): string[] {
  const rootFirst = (b: Branch) => (b.origin === "root" ? 0 : 1);
  return [...branches]
    .sort((a, b) => rootFirst(a) - rootFirst(b) || a.opened_at - b.opened_at || a.branch.localeCompare(b.branch))
    .map((b) => b.branch);
}

/**
 * The range zoomed by *k* (above 1 zooms out) about time *at*, which keeps its place; null, meaning the fit, once it
 * would span *fit* seconds or more, so zooming out stops at the whole run.
 */
export function zoomAbout(r: Range, at: number, k: number, fit: number): Range | null {
  const frac = (at - r.t0) / (r.t1 - r.t0);
  const span = Math.max(MIN_SPAN, (r.t1 - r.t0) * k);
  if (span >= fit) return null;
  return { t0: at - frac * span, t1: at + (1 - frac) * span };
}
