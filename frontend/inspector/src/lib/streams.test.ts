// SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

import { describe, expect, it } from "vitest";
import { claim, fromSnapshot, merge, outOfSync, type StreamState } from "./streams";
import type { Cursors, Decision, MetricSample, StreamItems } from "./types";

const decisions = (...ts: number[]): Decision[] =>
  ts.map((t) => ({ _t: t, at: t, kind: "phase", reason: "", branch: "", detail: {} }));
const samples = (...ts: number[]): MetricSample[] => ts.map((t) => ({ _t: t, memory: null, gpus: [] }));
const times = (s: StreamState, name: keyof StreamItems = "decision") => s.items[name].map((i) => i._t);

function merged(state: StreamState, starts: Cursors, batch: Partial<StreamItems>): StreamState {
  const r = merge(state, starts, batch);
  if ("gap" in r) throw new Error("unexpected gap in " + r.gap);
  return r.state;
}

describe("stream cursors", () => {
  it("starts from the snapshot's released counts", () => {
    const s = fromSnapshot({ decision: decisions(1, 2) }, { decision: 5 });
    expect(s.cursors.decision).toBe(5); // absolute: three older items were trimmed server-side
    expect(s.cursors.metrics).toBe(0);
  });
  it("claims consecutive ranges on the connection", () => {
    const conn: Cursors = { decision: 5 };
    expect(claim(conn, { decision: decisions(6, 7) })).toEqual({ decision: 5 });
    expect(claim(conn, { decision: decisions(8), metrics: samples(9) })).toEqual({ decision: 7, metrics: 0 });
    expect(conn).toEqual({ decision: 8, metrics: 1 });
  });
  it("appends a batch that continues the cursor", () => {
    const s = merged(
      fromSnapshot({ decision: decisions(1, 2) }, { decision: 2 }),
      { decision: 2 },
      { decision: decisions(3) },
    );
    expect(times(s)).toEqual([1, 2, 3]);
    expect(s.cursors.decision).toBe(3);
  });
  it("skips the overlap with what the snapshot already held", () => {
    const s = merged(
      fromSnapshot({ decision: decisions(1, 2, 3) }, { decision: 3 }),
      { decision: 1 },
      { decision: decisions(2, 3, 4) },
    );
    expect(times(s)).toEqual([1, 2, 3, 4]);
    expect(s.cursors.decision).toBe(4);
  });
  it("ignores a batch that is entirely old", () => {
    const s = fromSnapshot({ decision: decisions(1, 2) }, { decision: 2 });
    expect(merge(s, { decision: 0 }, { decision: decisions(1) })).toEqual({ state: s });
  });
  it("reports a gap when items were missed", () => {
    const r = merge(
      fromSnapshot({ decision: decisions(1) }, { decision: 1 }),
      { decision: 3 },
      { decision: decisions(4) },
    );
    expect(r).toEqual({ gap: "decision" });
  });
  it("does not modify the input state", () => {
    const s = fromSnapshot({ decision: decisions(1) }, { decision: 1 });
    merged(s, { decision: 1 }, { decision: decisions(2) });
    expect(times(s)).toEqual([1]);
    expect(s.cursors.decision).toBe(1);
  });
  it("trims capped streams from the head but keeps the cursor absolute", () => {
    const many = samples(...Array.from({ length: 4000 }, (_, i) => i));
    const s = merged(fromSnapshot({ metrics: many }, { metrics: 4000 }), { metrics: 4000 }, { metrics: samples(4000) });
    expect(s.items.metrics.length).toBe(4000);
    expect(s.items.metrics[0]._t).toBe(1);
    expect(s.cursors.metrics).toBe(4001);
  });
  it("ignores streams this client doesn't know", () => {
    const batch = JSON.parse('{"future": [{"_t": 1}]}') as Partial<StreamItems>;
    const s = fromSnapshot({}, {});
    expect(merge(s, {}, batch)).toEqual({ state: s });
  });
  it("detects a hello that disagrees with the client's cursors", () => {
    const s = fromSnapshot({}, { decision: 3 });
    expect(outOfSync({ decision: 3 }, s.cursors)).toBe(false);
    expect(outOfSync({ decision: 4 }, s.cursors)).toBe(true);
    expect(outOfSync({ decision: 2 }, s.cursors)).toBe(true);
  });
});
