// SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// State for the narrator panel: the server's status and entries, the call in flight, the viewer's choices (panel
// open, auto narration, pinned focus), which persist in localStorage when it is there, and the rules of automatic
// narration. One store serves the page: the drawer's Explain button explains items through it, and the answers land
// in the narrator's thread.

import { ApiError, fetchNarrator, postAsk, postNarrate, type Fetcher } from "./api";
import { current } from "./narrator";
import type { ItemRef, NarratorEntry, NarratorStatus } from "./types";

const KEY = "hyperloom-inspector.narrator";
const STATUS_RETRY_MS = 5000;

interface Saved {
  open: boolean;
  auto: boolean;
  focus: string;
}

function load(): Saved {
  // Auto narration starts off: each narration is an LLM call that costs money, so the viewer opts in.
  const saved: Saved = { open: true, auto: false, focus: "" };
  try {
    const raw = JSON.parse(localStorage.getItem(KEY) ?? "{}") as Partial<Saved>;
    if (typeof raw.open === "boolean") saved.open = raw.open;
    if (typeof raw.auto === "boolean") saved.auto = raw.auto;
    if (typeof raw.focus === "string") saved.focus = raw.focus.slice(0, 300);
  } catch {
    // Storage is a convenience; the defaults hold.
  }
  return saved;
}

export type Pending = null | "narrate" | "ask";
/** An item being explained or followed up on, with its display name. */
export interface Explained {
  ref: ItemRef;
  label: string;
}

export class NarratorStore {
  status = $state.raw<NarratorStatus | null>(null);
  pending = $state<Pending>(null);
  /** A question sent and not answered yet, shown in the thread meanwhile. */
  asking = $state("");
  open = $state(true);
  auto = $state(false);
  focus = $state("");
  /** The item whose explanation is pending. */
  explaining = $state.raw<Explained | null>(null);
  /** The item last explained: typed questions carry it until the viewer removes it. */
  followUp = $state.raw<Explained | null>(null);

  #fetch: Fetcher;
  /** Why the last call failed, cleared when the next one is sent; why the last status poll failed, cleared by a good one. */
  #callError = $state("");
  #pollError = $state("");
  /** The call in flight, settling to its error (`null` when it succeeded). */
  #inflight: Promise<unknown> | null = null;
  /** What the automatic triggers last saw: the phase, whether auto narration was armed, whether a narration was missing. */
  #phase: string | null = null;
  #armed = false;
  #missing = false;
  /** The latest automatic trigger (or viewer's narration); a retry asked for an earlier one is dropped. */
  #trigger = 0;
  #retry: ReturnType<typeof setTimeout> | undefined;

  constructor(fetcher?: Fetcher) {
    this.#fetch = fetcher ?? ((...a) => fetch(...a));
    Object.assign(this, load());
  }

  get available(): boolean {
    return this.status?.available ?? false;
  }

  get error(): string {
    return this.#callError || this.#pollError;
  }

  get latest(): { narration: NarratorEntry | null; answers: NarratorEntry[] } {
    return current(this.status?.entries ?? []);
  }

  /** The status at page load, asked again until the server answers: the page shows the narrator once it says it is on. */
  async load(): Promise<void> {
    await this.refresh();
    while (this.status === null) {
      await new Promise((r) => setTimeout(r, STATUS_RETRY_MS));
      await this.refresh();
    }
  }

  async refresh(): Promise<void> {
    try {
      this.status = await fetchNarrator(this.#fetch);
      this.#pollError = "";
    } catch (e) {
      this.#pollError = message(e);
    }
  }

  /** The viewer's narration (refresh, a new focus): forced, after a call in flight, and a refusal shows. */
  async narrate(): Promise<void> {
    if (!this.available) return;
    this.#nextTrigger();
    while (this.#inflight) await this.#inflight;
    await this.#run("narrate", () => postNarrate(true, this.focus, this.#fetch), true);
  }

  /**
   * The automatic trigger on the view: with the panel open, auto ticked and the narrator available, narrate when
   * that becomes so and on each phase change. A call that changes neither narrates nothing, so the status poll never
   * does. It asks for a narration of the phase, which began at `since` (-Infinity before the first).
   */
  onPhase(phase: string, since: number): void {
    const armed = this.#isArmed();
    const fire = armed && (!this.#armed || phase !== this.#phase);
    this.#phase = phase;
    this.#armed = armed;
    if (fire) void this.#autoNarrate(this.#nextTrigger(), since, true);
  }

  /** The automatic trigger on a gap: narrate when the clock comes to have no narration to show (a replay started over
   * or scrubbed back), with auto narration armed. Any narration shown answers it. */
  onMissing(missing: boolean): void {
    const fire = missing && !this.#missing && this.#isArmed();
    this.#missing = missing;
    if (fire) void this.#autoNarrate(this.#nextTrigger(), -Infinity, true);
  }

  /**
   * Ask a question; one sent while a narration is being written waits for it rather than being dropped. It is about
   * the follow-up item when there is one.
   */
  async ask(question: string): Promise<boolean> {
    const q = question.trim().slice(0, 500);
    if (!q || this.asking || !this.available) return false;
    this.asking = q;
    const ok = await this.#question(q, this.followUp?.ref);
    this.asking = "";
    return ok;
  }

  /**
   * Explain one item: the action behind the drawer's Explain button. Opens the panel, asks the
   * fixed question about the item (after a call in flight, as `ask` does) and, once answered, keeps the item for
   * follow-up questions. A press on the item already pending is ignored; one on another item waits its turn and
   * shows as the pending one. The pinned focus is left alone: the question is about the item, not the focus.
   */
  async explain(ref: ItemRef, question: string, label: string): Promise<boolean> {
    const q = question.trim().slice(0, 500);
    if (!q || !this.available || (this.explaining && sameItem(this.explaining.ref, ref))) return false;
    this.setOpen(true);
    const mine: Explained = { ref, label };
    this.explaining = mine;
    const ok = await this.#question(q, ref);
    if (ok) this.followUp = mine;
    if (this.explaining === mine) this.explaining = null;
    return ok;
  }

  clearFollowUp(): void {
    this.followUp = null;
  }

  setOpen(open: boolean): void {
    this.open = open;
    this.#save();
  }

  setAuto(auto: boolean): void {
    this.auto = auto;
    this.#save();
  }

  setFocus(focus: string): void {
    this.focus = focus.trim().slice(0, 300);
    this.#save();
  }

  #isArmed(): boolean {
    return this.open && this.auto && this.available;
  }

  /** Start a new trigger, dropping the retry pending for the one before. */
  #nextTrigger(): number {
    clearTimeout(this.#retry);
    return ++this.#trigger;
  }

  /**
   * One automatic narration for a trigger asking for a narration at or after `since`. Unforced, so the server hands
   * back the latest one when nothing changed, and quiet about a refusal. One skipped for a call in flight is sent when
   * that call ends; one the server refuses is asked once more after the wait the refusal names, and a failed one is
   * not. Either is dropped when the narration shown by then answers the trigger, or a newer trigger came. An attempt
   * sent at once is not checked: the entries shown may not have caught up with the view yet.
   */
  async #autoNarrate(trigger: number, since: number, first: boolean): Promise<void> {
    const late = !first || this.#inflight !== null;
    while (this.#inflight) await this.#inflight;
    if (trigger !== this.#trigger || !this.#isArmed() || (late && this.#answers(since))) return;
    const error = await this.#run("narrate", () => postNarrate(false, this.focus, this.#fetch), false);
    if (first && error instanceof ApiError && error.status === 429 && error.retryAfterSec !== undefined)
      this.#retry = setTimeout(() => void this.#autoNarrate(trigger, since, false), error.retryAfterSec * 1000);
  }

  /** Whether the narration shown describes a clock at or after `since`. */
  #answers(since: number): boolean {
    const shown = this.latest.narration;
    return shown !== null && shown.clock >= since;
  }

  async #question(q: string, item: ItemRef | undefined): Promise<boolean> {
    while (this.#inflight) await this.#inflight;
    return (await this.#run("ask", () => postAsk(q, this.focus, item, this.#fetch), true)) === null;
  }

  #run(kind: Pending, call: () => Promise<unknown>, loud: boolean): Promise<unknown> {
    const run = this.#send(kind, call, loud).finally(() => (this.#inflight = null));
    this.#inflight = run;
    return run;
  }

  /** Make the call, then reload the entries; settles to the call's error, `null` when it succeeded. */
  async #send(kind: Pending, call: () => Promise<unknown>, loud: boolean): Promise<unknown> {
    this.pending = kind;
    this.#callError = "";
    let error: unknown = null;
    try {
      await call();
    } catch (e) {
      error = e;
      if (loud || !(e instanceof ApiError && e.status === 429)) this.#callError = message(e);
    } finally {
      this.pending = null;
    }
    await this.refresh();
    return error;
  }

  #save(): void {
    try {
      localStorage.setItem(KEY, JSON.stringify({ open: this.open, auto: this.auto, focus: this.focus }));
    } catch {
      // Storage is a convenience; the choice still holds for this page.
    }
  }
}

/** Whether two references name the same item. */
export const sameItem = (a: ItemRef, b: ItemRef): boolean => a.kind === b.kind && a.id === b.id;

function message(e: unknown): string {
  return e instanceof Error ? e.message : String(e);
}
