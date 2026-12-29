// SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

import { describe, expect, it } from "vitest";
import { InspectorStore, type EventSourceLike } from "./store.svelte";
import type { Decision } from "./types";

class FakeSource implements EventSourceLike {
  listeners = new Map<string, (e: { data: string }) => void>();
  closed = false;
  onerror: ((e: Event) => void) | null = null;
  addEventListener(type: string, fn: (e: { data: string }) => void) {
    this.listeners.set(type, fn);
  }
  close() {
    this.closed = true;
  }
  emit(type: string, data: unknown) {
    this.listeners.get(type)!({ data: JSON.stringify(data) });
  }
}

const items = (...ts: number[]): Decision[] =>
  ts.map((t) => ({ _t: t, at: t, kind: "phase", reason: "", branch: "", detail: {} }));
const tick = () => new Promise((r) => setTimeout(r, 0));

function view(extra: Record<string, unknown> = {}) {
  return {
    version: 1,
    clock: { mode: "live", now: 0 },
    run: { session_id: "s1", scheduler: { started_at: 1, state: "running" }, end: null },
    summary: { phase: "prelude" },
    tests: [],
    artifact_count: 1,
    released: { decision: 0 },
    ...extra,
  };
}

/** A server with a mutable snapshot; counts requests per path. */
function harness() {
  const server = {
    snapshot: { ...view(), streams: {} } as Record<string, unknown>,
    hits: {} as Record<string, number>,
    /** What /api/artifacts answers with an error, or null for the list. */
    artifactsError: null as string | null,
  };
  const fetcher = (async (url: string) => {
    const path = url.split("?")[0];
    server.hits[path] = (server.hits[path] ?? 0) + 1;
    if (path === "api/artifacts" && server.artifactsError != null)
      return new Response(JSON.stringify({ error: server.artifactsError }), { status: 500 });
    const body = path === "api/artifacts" ? { artifacts: [{ path: "MB-manifest.json" }] } : server.snapshot;
    return new Response(JSON.stringify(body), { status: 200 });
  }) as typeof fetch;
  const sources: FakeSource[] = [];
  const frames: (() => void)[] = [];
  const store = new InspectorStore({
    fetcher,
    openStream: () => {
      sources.push(new FakeSource());
      return sources.at(-1)!;
    },
    frame: (cb) => frames.push(cb),
    wall: () => 1000,
  });
  const flush = () => frames.splice(0).forEach((cb) => cb());
  return { server, store, sources, frames, flush };
}

describe("InspectorStore", () => {
  it("loads the snapshot and artifacts, then connects", async () => {
    const h = harness();
    h.server.snapshot = { ...view({ released: { decision: 2 } }), streams: { decision: items(1, 2) } };
    await h.store.start();
    expect(h.store.view?.summary.phase).toBe("prelude");
    expect(h.store.streams.decision.length).toBe(2);
    expect(h.store.artifacts.length).toBe(1);
    expect(h.store.connection).toBe("connecting");
    h.sources[0].emit("hello", { released: { decision: 2 } });
    expect(h.store.connection).toBe("connected");
  });

  it("holds only the latest view while no frame runs, as in a hidden tab", async () => {
    const h = harness();
    await h.store.start();
    const es = h.sources[0];
    es.emit("hello", { released: { decision: 0 } });
    for (let version = 2; version < 500; version++) es.emit("view", view({ version }));
    es.emit("items", { items: { decision: items(1) } });
    es.emit("view", view({ version: 500, summary: { phase: "final" } }));
    expect(h.store.pending).toBe(3);
    h.flush();
    expect(h.store.view?.version).toBe(500);
    expect(h.store.view?.summary.phase).toBe("final");
    expect(h.store.streams.decision.map((i) => i._t)).toEqual([1]);
  });

  it("applies a burst of messages in one frame, last view wins", async () => {
    const h = harness();
    await h.store.start();
    const es = h.sources[0];
    es.emit("hello", { released: { decision: 0 } });
    es.emit("items", { items: { decision: items(1, 2) } });
    es.emit("view", view({ version: 2, summary: { phase: "explore" } }));
    es.emit("items", { items: { decision: items(3) } });
    es.emit("view", view({ version: 3, summary: { phase: "final" } }));
    expect(h.frames.length).toBe(1);
    expect(h.store.streams.decision.length).toBe(0);
    h.flush();
    expect(h.store.streams.decision.map((i) => i._t)).toEqual([1, 2, 3]);
    expect(h.store.view?.summary.phase).toBe("final");
    expect(h.server.hits["api/snapshot"]).toBe(1);
  });

  it("takes the run's end and its scheduler's state from a view that changes nothing else", async () => {
    const h = harness();
    await h.store.start();
    h.sources[0].emit("hello", { released: { decision: 0 } });
    const ended = { session_id: "s1", scheduler: { started_at: 1, state: "ended" }, end: { at: 50, recorded: true } };
    h.sources[0].emit("view", view({ version: 2, run: ended }));
    h.flush();
    expect(h.store.view?.run.end).toEqual({ at: 50, recorded: true });
    expect(h.store.view?.run.scheduler?.state).toBe("ended");
    expect(h.server.hits["api/snapshot"]).toBe(1);
  });

  it("refetches the snapshot when hello disagrees, merging items that arrive meanwhile", async () => {
    const h = harness();
    await h.store.start();
    const es = h.sources[0];
    // Two events were released between the snapshot and the connection.
    h.server.snapshot = { ...view({ released: { decision: 2 } }), streams: { decision: items(1, 2) } };
    es.emit("hello", { released: { decision: 2 } });
    h.flush();
    es.emit("items", { items: { decision: items(3) } });
    expect(h.frames.length).toBe(0); // held until the snapshot is back
    await tick();
    h.flush();
    expect(h.store.streams.decision.map((i) => i._t)).toEqual([1, 2, 3]);
    expect(h.server.hits["api/snapshot"]).toBe(2);
  });

  it("refetches again when a batch starts past a stale snapshot", async () => {
    const h = harness();
    await h.store.start();
    const es = h.sources[0];
    // The resync's snapshot lags the connection: it holds 1 decision while the stream is already at 3.
    h.server.snapshot = { ...view({ released: { decision: 1 } }), streams: { decision: items(1) } };
    es.emit("hello", { released: { decision: 3 } });
    h.flush();
    es.emit("items", { items: { decision: items(4) } });
    await tick();
    h.server.snapshot = { ...view({ released: { decision: 4 } }), streams: { decision: items(1, 2, 3, 4) } };
    h.flush(); // the batch starts at 3, past the cursor 1: a gap
    await tick();
    expect(h.server.hits["api/snapshot"]).toBe(3);
    expect(h.store.streams.decision.map((i) => i._t)).toEqual([1, 2, 3, 4]);
  });

  it("starts over on reset", async () => {
    const h = harness();
    await h.store.start();
    h.sources[0].emit("reset", { reset: true });
    await tick();
    await tick();
    expect(h.sources[0].closed).toBe(true);
    expect(h.sources.length).toBe(2);
    expect(h.server.hits["api/snapshot"]).toBe(2);
  });

  it("marks the connection reconnecting on an error", async () => {
    const h = harness();
    await h.store.start();
    h.sources[0].onerror!(new Event("error"));
    expect(h.store.connection).toBe("reconnecting");
  });

  it("reloads artifacts when the view's count changes", async () => {
    const h = harness();
    await h.store.start();
    h.sources[0].emit("view", view({ artifact_count: 2 }));
    h.flush();
    await tick();
    expect(h.server.hits["api/artifacts"]).toBe(2);
  });

  it("shows a failed artifact fetch as an error badge, and the next view fetches again", async () => {
    const h = harness();
    await h.store.start();
    h.server.artifactsError = "disk full";
    h.sources[0].emit("view", view({ artifact_count: 2 }));
    h.flush();
    await tick();
    expect(h.store.badges).toContainEqual({ level: "error", text: "Could not load the artifact list: disk full" });
    h.server.artifactsError = null;
    h.sources[0].emit("view", view({ artifact_count: 2 }));
    h.flush();
    await tick();
    expect(h.server.hits["api/artifacts"]).toBe(3);
    expect(h.store.badges).toEqual([]);
  });

  it("reports a failed start", async () => {
    const store = new InspectorStore({
      fetcher: (async () => new Response("{}", { status: 500 })) as typeof fetch,
      openStream: () => new FakeSource(),
      frame: (cb) => cb(),
    });
    await store.start();
    expect(store.error).toBe("HTTP 500");
    expect(store.connection).toBe("closed");
  });
});
