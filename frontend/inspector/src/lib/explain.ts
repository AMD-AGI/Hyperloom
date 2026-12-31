// SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// "Explain this": the reference the server looks up for a drawer selection, a short name for it, and the one question
// asked per kind. Pure, so the drawer and the narrator's thread share it.

import { shortId } from "./tabs/rows";
import type { Decision, ItemRef, View } from "./types";
import type { Selection } from "./ui.svelte";

export type { ItemRef };

/** What the labels are looked up in; the InspectorStore fits. */
export interface Records {
  view: View | null;
  streams: { decision: Decision[] };
}

const LABEL_CHARS = 60;
const clip = (s: string) => (s.length > LABEL_CHARS ? s.slice(0, LABEL_CHARS - 1) + "…" : s);

const sameDecision = (a: Decision, b: Decision) =>
  a.at === b.at && a.kind === b.kind && a.branch === b.branch && a.reason === b.reason;

/**
 * The reference for a drawer selection; null for one with nothing to explain (a writer, a raw record). A decision is
 * named by its place in the decision stream, found by value, so a row refetched after a replay scrub still finds it.
 */
export function refFor(sel: Selection, decisions: Decision[]): ItemRef | null {
  switch (sel.kind) {
    case "test":
    case "branch":
    case "commit":
      return { kind: sel.kind, id: sel.id };
    case "judge":
      return { kind: "judge_call", id: String(sel.id) };
    case "decision": {
      const i = decisions.findIndex((d) => sameDecision(d, sel.item));
      return i < 0 ? null : { kind: "decision", id: String(i) };
    }
    case "writer":
    case "raw":
      return null;
  }
}

/** A short display name for the item: the thread's header and the follow-up chip. */
export function labelFor(ref: ItemRef, rec: Records): string {
  switch (ref.kind) {
    case "test":
    case "commit":
      return `${ref.kind} ${shortId(ref.id)}`;
    case "branch":
      return `branch ${ref.id}`;
    case "judge_call":
      return `judge call ${ref.id}`;
    case "decision": {
      const d = rec.streams.decision[Number(ref.id)];
      return d ? `${d.kind}: ${clip(d.reason)}` : `decision ${ref.id}`;
    }
  }
}

/** The one question asked for each kind of item, so pressing Explain on the same item always asks the same thing. */
export function questionFor(ref: ItemRef, rec: Records): string {
  const label = labelFor(ref, rec);
  switch (ref.kind) {
    case "test":
      return `Explain ${label}: what did it measure, how did it go, and why?`;
    case "branch":
      return `Explain ${label}: what has it tried, how is it doing against the run, and is anything wrong with it?`;
    case "commit":
      return `Explain ${label}: what did it gain over its parent, did it merge, and why?`;
    case "decision":
      // A full stop, not a colon: the server masks `name: value` shapes, and a reason can end in such a name.
      return `Explain the scheduler's decision ${label}. What did it decide, and why?`;
    case "judge_call":
      return `Explain ${label}: what was the judge asked, what did it decide, and what came of it?`;
  }
}
