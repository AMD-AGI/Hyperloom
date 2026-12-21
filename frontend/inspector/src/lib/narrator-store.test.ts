// SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

import { afterEach, describe, expect, it, vi } from "vitest";
import { NarratorStore } from "./narrator-store.svelte";

type Call = { url: string; method: string; body?: string; type?: string };
type Reply = [number, unknown];

/** A fetch that records calls and answers GETs with `status`, POSTs from `posts` in order. */
function server(status: unknown, posts: Reply[] = []) {
  const calls: Call[] = [];
  const fetcher = (async (url: string, init?: RequestInit) => {
    const headers = (init?.headers ?? {}) as Record<string, string>;
    calls.push({ url, method: init?.method ?? "GET", body: init?.body as string, type: headers["Content-Type"] });
    const [code, body] = init?.method === "POST" ? (posts.shift() ?? [200, {}]) : [200, status];
    return new Response(JSON.stringify(body), { status: code });
  }) as typeof fetch;
  return { calls, fetcher };
}

const entry = (id: string, kind: "narration" | "answer", text = "x") => ({ id, kind, text, clock: 1 });
const ready = (entries: unknown[] = []) => ({ available: true, reason: null, entries });
const settle = (ms = 20) => new Promise((r) => setTimeout(r, ms));
const posts = (calls: Call[]) => calls.filter((c) => c.method === "POST").map((c) => c.url);

/** A store whose status is loaded, with the panel open and auto narration ticked. */
async function armed(fetcher: typeof fetch): Promise<NarratorStore> {
  const n = new NarratorStore(fetcher);
  await n.refresh();
  n.setOpen(true);
  n.setAuto(true);
  return n;
}

describe("NarratorStore", () => {
  afterEach(() => {
    vi.useRealTimers();
    vi.unstubAllGlobals();
  });
  it("narrates automatically only once the viewer ticks auto, a choice the page remembers", async () => {
    const { calls, fetcher } = server(ready());
    const n = new NarratorStore(fetcher);
    await n.refresh();
    n.onPhase("explore", 10);
    n.onMissing(true);
    await settle();
    expect([n.open, n.auto, posts(calls)]).toEqual([true, false, []]);
    const saved = new Map<string, string>();
    const setItem = (k: string, v: string) => void saved.set(k, v);
    vi.stubGlobal("localStorage", { getItem: (k: string) => saved.get(k) ?? null, setItem });
    const ticking = new NarratorStore(fetcher);
    ticking.setFocus("memory");
    ticking.setAuto(true);
    expect(JSON.parse(saved.get("hyperloom-inspector.narrator")!)).toEqual({ open: true, auto: true, focus: "memory" });
    expect(new NarratorStore(fetcher).auto).toBe(true);
    ticking.setAuto(false);
    expect(JSON.parse(saved.get("hyperloom-inspector.narrator")!)).toEqual({
      open: true,
      auto: false,
      focus: "memory",
    });
    expect(new NarratorStore(fetcher).auto).toBe(false);
  });
  it("loads the status at start, asking again until the server answers", async () => {
    vi.useFakeTimers();
    let answers = 0;
    const fetcher = (async () => {
      if (++answers < 3) throw new TypeError("Failed to fetch");
      return new Response(JSON.stringify({ available: false, reason: "off", entries: [] }));
    }) as typeof fetch;
    const n = new NarratorStore(fetcher);
    const loading = n.load();
    await vi.advanceTimersByTimeAsync(0);
    expect(n.status).toBeNull();
    await vi.advanceTimersByTimeAsync(10_000);
    await loading;
    expect([answers, n.available, n.status?.reason]).toEqual([3, false, "off"]);
    await vi.advanceTimersByTimeAsync(60_000);
    expect(answers).toBe(3);
  });
  it("clears a failed status poll's error at the next good poll, and keeps a failed call's", async () => {
    let down = true;
    const fetcher = (async (_url: string, init?: RequestInit) => {
      if (init?.method === "POST") return new Response(JSON.stringify({ error: "boom" }), { status: 502 });
      if (down) throw new TypeError("Failed to fetch");
      return new Response(JSON.stringify(ready()), { status: 200 });
    }) as typeof fetch;
    const n = new NarratorStore(fetcher);
    await n.refresh();
    expect(n.error).toBe("Failed to fetch");
    down = false;
    await n.refresh();
    expect(n.error).toBe("");
    expect(await n.ask("why?")).toBe(false);
    await n.refresh();
    expect(n.error).toBe("boom");
  });
  it("narrates with the pinned focus as JSON and reloads the entries", async () => {
    const { calls, fetcher } = server(ready([entry("1", "narration", "All quiet")]), [[200, {}]]);
    const n = new NarratorStore(fetcher);
    await n.refresh();
    n.setFocus("  memory ");
    await n.narrate();
    const post = calls.find((c) => c.method === "POST")!;
    expect(post.url).toBe("api/narrate?force=1");
    expect(post.type).toBe("application/json");
    expect(JSON.parse(post.body!)).toEqual({ focus: "memory" });
    expect(n.latest.narration?.text).toBe("All quiet");
    expect(n.pending).toBeNull();
  });
  it("shows the narrator only once the server says it is on", async () => {
    const on = new NarratorStore(server(ready()).fetcher);
    const off = new NarratorStore(server({ available: false, reason: "off", entries: [] }).fetcher);
    expect(on.available).toBe(false);
    await Promise.all([on.refresh(), off.refresh()]);
    expect([on.available, off.available]).toEqual([true, false]);
  });
  it("does nothing when no LLM is configured", async () => {
    const { calls, fetcher } = server({ available: false, reason: "no LLM credentials", entries: [] });
    const n = new NarratorStore(fetcher);
    await n.refresh();
    await n.narrate();
    expect(await n.ask("why?")).toBe(false);
    expect(calls.every((c) => c.method === "GET")).toBe(true);
    expect(n.status?.reason).toBe("no LLM credentials");
  });
  it("keeps an automatic refusal quiet and shows one the viewer asked for", async () => {
    const busy: Reply = [429, { error: "the narrator is already writing" }];
    const { fetcher } = server(ready(), [busy, busy]);
    const n = await armed(fetcher);
    n.onPhase("explore", 10);
    await settle();
    expect(n.error).toBe("");
    await n.narrate();
    expect(n.error).toBe("the narrator is already writing");
  });
  it("narrates automatically on arming and on a phase change, never on a status poll or with auto off", async () => {
    const { calls, fetcher } = server(ready([entry("1", "narration")]));
    const n = await armed(fetcher);
    n.onPhase("baseline", 0);
    await settle();
    await n.refresh();
    n.onPhase("baseline", 0);
    n.onMissing(false);
    await settle();
    expect(posts(calls)).toEqual(["api/narrate?force=0"]);
    n.onPhase("explore", 10);
    await settle();
    expect(posts(calls)).toHaveLength(2);
    n.setAuto(false);
    n.onPhase("exploit", 20);
    n.onMissing(true);
    await settle();
    expect(posts(calls)).toHaveLength(2);
  });
  it("narrates automatically when the clock comes to have no narration to show", async () => {
    const { calls, fetcher } = server(ready());
    const n = await armed(fetcher);
    n.onPhase("explore", 10);
    n.onMissing(false);
    await settle();
    n.onMissing(true);
    await settle();
    expect(posts(calls)).toEqual(["api/narrate?force=0", "api/narrate?force=0"]);
  });
  it("asks a narration the server refused once more after the wait it names, and a failed one never", async () => {
    const gap: Reply = [
      429,
      { error: "a narration was written 19s ago; the minimum gap is 20s", retry_after_sec: 0.01 },
    ];
    const { calls, fetcher } = server(ready(), [gap, gap, [502, { error: "boom" }]]);
    const n = await armed(fetcher);
    n.onPhase("explore", 10);
    await settle(60);
    expect(posts(calls)).toEqual(["api/narrate?force=0", "api/narrate?force=0"]);
    expect(n.error).toBe("");
    n.onPhase("exploit", 20);
    await settle(60);
    expect(posts(calls)).toHaveLength(3);
    expect(n.error).toBe("boom");
  });
  it("asks an automatic narration skipped for a call in flight again once that call ends", async () => {
    let release = () => {};
    const gate = new Promise<void>((r) => (release = r));
    const calls: string[] = [];
    const fetcher = (async (url: string, init?: RequestInit) => {
      if (init?.method === "POST") {
        calls.push(url);
        if (url === "api/ask") await gate;
      }
      return new Response(JSON.stringify(ready()), { status: 200 });
    }) as typeof fetch;
    const n = await armed(fetcher);
    const asking = n.ask("what now?");
    await Promise.resolve();
    n.onPhase("explore", 10);
    await settle();
    expect(calls).toEqual(["api/ask"]);
    release();
    await asking;
    await settle();
    expect(calls).toEqual(["api/ask", "api/narrate?force=0"]);
  });
  it("asks once more after the wait the second of two triggers for one seek, refused by the gap", async () => {
    vi.useFakeTimers();
    const gap: Reply = [429, { error: "a narration was written 4s ago; the minimum gap is 20s", retry_after_sec: 16 }];
    const replies: Reply[] = [gap, gap, [200, {}]];
    const calls: string[] = [];
    let n: NarratorStore | undefined;
    const fetcher = (async (url: string, init?: RequestInit) => {
      if (init?.method === "POST") calls.push(url);
      // The status reload after the phase's refused narration leaves the clock with nothing to show.
      else if (calls.length === 1) n?.onMissing(true);
      const [code, body] = init?.method === "POST" ? replies.shift()! : [200, ready()];
      return new Response(JSON.stringify(body), { status: code });
    }) as typeof fetch;
    n = await armed(fetcher);
    n.onPhase("explore", 10);
    await vi.advanceTimersByTimeAsync(15_999);
    expect(calls).toEqual(["api/narrate?force=0", "api/narrate?force=0"]);
    await vi.advanceTimersByTimeAsync(1);
    expect(calls).toEqual(["api/narrate?force=0", "api/narrate?force=0", "api/narrate?force=0"]);
    expect(replies).toEqual([]);
  });
  it("asks once more after the wait a trigger held behind a narration and refused by the gap", async () => {
    vi.useFakeTimers();
    const gap: Reply = [429, { error: "a narration was written 0s ago; the minimum gap is 20s", retry_after_sec: 20 }];
    const replies: Reply[] = [[200, {}], gap, [200, {}]];
    let release = () => {};
    const gate = new Promise<void>((r) => (release = r));
    const calls: string[] = [];
    // The baseline's narration, at clock 1, does not answer the phase that began at 10.
    const status = ready([entry("1", "narration")]);
    const fetcher = (async (url: string, init?: RequestInit) => {
      if (init?.method !== "POST") return new Response(JSON.stringify(status), { status: 200 });
      calls.push(url);
      if (calls.length === 1) await gate;
      const [code, body] = replies.shift()!;
      return new Response(JSON.stringify(body), { status: code });
    }) as typeof fetch;
    const n = await armed(fetcher);
    n.onPhase("baseline", 0);
    await vi.advanceTimersByTimeAsync(0);
    n.onPhase("explore", 10);
    release();
    await vi.advanceTimersByTimeAsync(19_999);
    expect(calls).toEqual(["api/narrate?force=0", "api/narrate?force=0"]);
    await vi.advanceTimersByTimeAsync(1);
    expect(calls).toEqual(["api/narrate?force=0", "api/narrate?force=0", "api/narrate?force=0"]);
    expect(replies).toEqual([]);
  });
  it("drops the retry of a refused narration when auto is unticked during the wait", async () => {
    vi.useFakeTimers();
    const gap: Reply = [429, { error: "a narration was written 0s ago; the minimum gap is 20s", retry_after_sec: 20 }];
    const { calls, fetcher } = server(ready(), [gap, [200, {}]]);
    const n = await armed(fetcher);
    n.onPhase("explore", 10);
    await vi.advanceTimersByTimeAsync(10_000);
    n.setAuto(false);
    await vi.advanceTimersByTimeAsync(20_000);
    expect(posts(calls)).toEqual(["api/narrate?force=0"]);
  });
  it.each(["phase", "gap"])(
    "drops a trigger held behind a narration that answers it, at a page load with auto saved (%s first)",
    async (firstTrigger) => {
      const gap: Reply = [
        429,
        { error: "a narration was written 0s ago; the minimum gap is 20s", retry_after_sec: 0.01 },
      ];
      const replies: Reply[] = [[200, {}], gap, [200, {}]];
      let shown: unknown[] = [];
      let release = () => {};
      const gate = new Promise<void>((r) => (release = r));
      const calls: string[] = [];
      const fetcher = (async (url: string, init?: RequestInit) => {
        if (init?.method !== "POST") return new Response(JSON.stringify(ready(shown)), { status: 200 });
        calls.push(url);
        if (calls.length === 1) {
          await gate;
          shown = [{ ...entry("1", "narration"), clock: 50 }];
        }
        const [code, body] = replies.shift()!;
        return new Response(JSON.stringify(body), { status: code });
      }) as typeof fetch;
      const n = await armed(fetcher);
      if (firstTrigger === "phase") n.onPhase("explore", 40);
      n.onMissing(true);
      n.onPhase("explore", 40);
      release();
      await settle(80);
      expect(calls).toEqual(["api/narrate?force=0"]);
    },
  );
  it("sends a trimmed question and reports failures", async () => {
    const { calls, fetcher } = server(ready(), [
      [200, {}],
      [502, { error: "RuntimeError: boom" }],
    ]);
    const n = new NarratorStore(fetcher);
    await n.refresh();
    expect(await n.ask("  ")).toBe(false);
    expect(await n.ask(" what is running? ")).toBe(true);
    expect(JSON.parse(calls.find((c) => c.method === "POST")!.body!)).toEqual({ question: "what is running?" });
    expect(await n.ask("again")).toBe(false);
    expect(n.error).toBe("RuntimeError: boom");
    expect(n.asking).toBe("");
  });
  it("holds a question asked during a narration until the narration is written", async () => {
    let release = () => {};
    const gate = new Promise<void>((r) => (release = r));
    const calls: string[] = [];
    const fetcher = (async (url: string, init?: RequestInit) => {
      if (init?.method === "POST") {
        calls.push(url);
        if (url.startsWith("api/narrate")) await gate;
      }
      return new Response(JSON.stringify(ready()), { status: 200 });
    }) as typeof fetch;
    const n = new NarratorStore(fetcher);
    await n.refresh();
    const narrating = n.narrate();
    const asking = n.ask("what now?");
    await Promise.resolve();
    expect(calls).toEqual(["api/narrate?force=1"]);
    release();
    await narrating;
    expect(await asking).toBe(true);
    expect(calls).toEqual(["api/narrate?force=1", "api/ask"]);
  });
  it("runs a forced narration after the call in flight, in place of the automatic one skipped for it", async () => {
    let release = () => {};
    const gate = new Promise<void>((r) => (release = r));
    const calls: string[] = [];
    const fetcher = (async (url: string, init?: RequestInit) => {
      if (init?.method === "POST") {
        calls.push(url);
        if (url === "api/ask") await gate;
      }
      return new Response(JSON.stringify(ready()), { status: 200 });
    }) as typeof fetch;
    const n = await armed(fetcher);
    const asking = n.ask("what now?");
    await Promise.resolve();
    n.onPhase("explore", 10);
    const forced = n.narrate();
    expect(calls).toEqual(["api/ask"]);
    release();
    await Promise.all([asking, forced]);
    await settle();
    expect(calls).toEqual(["api/ask", "api/narrate?force=1"]);
  });
  it("explains an item in the open panel and keeps it for follow-ups", async () => {
    const { calls, fetcher } = server(ready(), [
      [200, {}],
      [200, {}],
      [200, {}],
    ]);
    const n = new NarratorStore(fetcher);
    await n.refresh();
    n.setOpen(false);
    n.setFocus("memory");
    const ref = { kind: "test", id: "r1" } as const;
    expect(await n.ask("plain")).toBe(true);
    const explaining = n.explain(ref, "Explain test r1: what did it measure, how did it go, and why?", "test r1");
    expect(n.open).toBe(true);
    expect(n.explaining).toEqual({ ref, label: "test r1" });
    expect(await explaining).toBe(true);
    expect(n.explaining).toBeNull();
    expect(n.followUp).toEqual({ ref, label: "test r1" });
    expect(n.focus).toBe("memory");
    expect(await n.ask("and then?")).toBe(true);
    const bodies = calls.filter((c) => c.method === "POST").map((c) => JSON.parse(c.body!));
    expect(bodies).toEqual([
      { question: "plain", focus: "memory" },
      { question: "Explain test r1: what did it measure, how did it go, and why?", focus: "memory", item: ref },
      { question: "and then?", focus: "memory", item: ref },
    ]);
  });
  it("drops the follow-up item when cleared and keeps none after a failed explanation", async () => {
    const { calls, fetcher } = server(ready(), [
      [200, {}],
      [200, {}],
      [502, { error: "boom" }],
    ]);
    const n = new NarratorStore(fetcher);
    await n.refresh();
    expect(await n.explain({ kind: "branch", id: "b01" }, "Explain branch b01: …", "branch b01")).toBe(true);
    n.clearFollowUp();
    expect(n.followUp).toBeNull();
    expect(await n.ask("next?")).toBe(true);
    expect(await n.explain({ kind: "decision", id: "7" }, "Explain the scheduler's decision …", "stop: held")).toBe(
      false,
    );
    expect(n.explaining).toBeNull();
    expect(n.followUp).toBeNull();
    expect(n.error).toBe("boom");
    const bodies = calls.filter((c) => c.method === "POST").map((c) => JSON.parse(c.body!));
    expect(bodies[1]).toEqual({ question: "next?" });
  });
  it("waits for a call in flight and ignores a second press on the pending item", async () => {
    let release = () => {};
    const gate = new Promise<void>((r) => (release = r));
    const calls: string[] = [];
    const fetcher = (async (url: string, init?: RequestInit) => {
      if (init?.method === "POST") {
        calls.push(url);
        if (url.startsWith("api/narrate")) await gate;
      }
      return new Response(JSON.stringify(ready()), { status: 200 });
    }) as typeof fetch;
    const n = new NarratorStore(fetcher);
    await n.refresh();
    const ref = { kind: "commit", id: "c1" } as const;
    const narrating = n.narrate();
    const explaining = n.explain(ref, "Explain commit c1: …", "commit c1");
    expect(await n.explain({ ...ref }, "Explain commit c1: …", "commit c1")).toBe(false);
    await Promise.resolve();
    expect(calls).toEqual(["api/narrate?force=1"]);
    expect(n.explaining?.label).toBe("commit c1");
    release();
    await narrating;
    expect(await explaining).toBe(true);
    expect(calls).toEqual(["api/narrate?force=1", "api/ask"]);
    expect(n.explaining).toBeNull();
  });
});
