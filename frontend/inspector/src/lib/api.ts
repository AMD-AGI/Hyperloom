// SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Typed client for the Inspector's HTTP API. Paths are relative, so the page also works behind a path prefix.

import type {
  Artifact,
  ArtifactPayload,
  Clock,
  DiffPayload,
  ItemRef,
  JudgeConversation,
  NarratorEntry,
  NarratorStatus,
  Snapshot,
} from "./types";

export type Fetcher = typeof fetch;

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
    /** How long the server asks to wait before asking again (the narrator's 429), when it names a wait. */
    readonly retryAfterSec?: number,
  ) {
    super(message);
  }
}

/** A GET, or a POST when `post` is set; a POST with a body sends it as JSON, as the narrator's routes require. */
async function call<T>(
  fetcher: Fetcher,
  path: string,
  params?: Record<string, string>,
  post: boolean | { body: unknown } = false,
): Promise<T> {
  const q = params ? "?" + new URLSearchParams(params).toString() : "";
  const init: RequestInit = { cache: "no-store", method: post ? "POST" : "GET" };
  if (typeof post === "object") {
    init.headers = { "Content-Type": "application/json" };
    init.body = JSON.stringify(post.body);
  }
  const r = await fetcher(path + q, init);
  const body = (await r.json().catch(() => ({}))) as { error?: string; retry_after_sec?: number };
  if (!r.ok) throw new ApiError(body.error || `HTTP ${r.status}`, r.status, body.retry_after_sec);
  return body as T;
}

export const fetchSnapshot = (fetcher: Fetcher = fetch) => call<Snapshot>(fetcher, "api/snapshot");

export const fetchArtifacts = async (fetcher: Fetcher = fetch) =>
  (await call<{ artifacts?: Artifact[] }>(fetcher, "api/artifacts")).artifacts ?? [];

export interface ArtifactQuery {
  mode?: "json" | "jsonl" | "text";
  offset?: number;
}

export function fetchArtifact(path: string, opts: ArtifactQuery = {}, fetcher: Fetcher = fetch) {
  const params: Record<string, string> = { path };
  for (const [k, v] of Object.entries(opts)) if (v != null) params[k] = String(v);
  return call<ArtifactPayload>(fetcher, "api/artifact", params);
}

export const fetchDiff = (a: string, b: string, fetcher: Fetcher = fetch) =>
  call<DiffPayload>(fetcher, "api/diff", { a, b });

/** The prompt, reply and error of judge call *callId*, its number in the judge's log. */
export const fetchConversation = (callId: number, fetcher: Fetcher = fetch) =>
  call<JudgeConversation>(fetcher, "api/conversation", { call_id: String(callId) });

export interface ReplayControl {
  t?: number;
  speed?: number;
  paused?: boolean;
}

export function postReplay(ctl: ReplayControl, fetcher: Fetcher = fetch) {
  const params: Record<string, string> = {};
  if (ctl.t != null) params.t = String(ctl.t);
  if (ctl.speed != null) params.speed = String(ctl.speed);
  if (ctl.paused != null) params.paused = ctl.paused ? "1" : "0";
  return call<Clock>(fetcher, "api/replay", params, true);
}

export const fetchNarrator = (fetcher: Fetcher = fetch) => call<NarratorStatus>(fetcher, "api/narrator");

/** A narration (`reused` when nothing it describes changed since the latest one) or an answer. */
export interface NarratorReply {
  entry: NarratorEntry;
  reused: boolean;
}

export function postNarrate(force: boolean, focus: string, fetcher: Fetcher = fetch) {
  const body = focus ? { focus } : {};
  return call<NarratorReply>(fetcher, "api/narrate", { force: force ? "1" : "0" }, { body });
}

/** A question, about one item ("Explain this") when `item` is given: the server adds the item's facts to the prompt. */
export function postAsk(question: string, focus: string, item?: ItemRef, fetcher: Fetcher = fetch) {
  const body: { question: string; focus?: string; item?: ItemRef } = { question };
  if (focus) body.focus = focus;
  if (item) body.item = item;
  return call<NarratorReply>(fetcher, "api/ask", undefined, { body });
}
