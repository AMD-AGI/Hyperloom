// SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Client side of the stream cursors in watcher.py. Cursors are absolute item counts per stream, so they stay valid
// after the server or the client drops old items. The SSE connection keeps its own cursors, starting at the `hello`
// event's `released`; each `items` batch continues from there, which gives every batch an absolute start. A batch
// that starts past the client's cursor means items were missed (the page must refetch the snapshot); one that starts
// before it overlaps what the snapshot already held, and the overlap is skipped.

import { STREAM_NAMES, type Cursors, type StreamItems, type StreamName } from "./types";

export interface StreamState {
  items: StreamItems;
  cursors: Record<StreamName, number>;
}

/** Most items kept per stream; older ones are dropped from the head (cursors stay absolute). */
export const CAPS: Partial<Record<StreamName, number>> = { metrics: 4000 };

export function emptyItems(): StreamItems {
  return { decision: [], metrics: [] };
}

export function fromSnapshot(streams: Partial<StreamItems>, released: Cursors): StreamState {
  const items = emptyItems();
  const cursors = { decision: 0, metrics: 0 };
  for (const n of STREAM_NAMES) {
    set(items, n, cap(n, streams[n] ?? []));
    cursors[n] = released[n] ?? items[n].length;
  }
  return { items, cursors };
}

/** Where each stream in *batch* starts, given the connection cursors; advances *conn* past the batch. */
export function claim(conn: Cursors, batch: Partial<StreamItems>): Cursors {
  const starts: Cursors = {};
  for (const name of STREAM_NAMES) {
    const got = batch[name];
    if (!got) continue;
    const at = conn[name] ?? 0;
    starts[name] = at;
    conn[name] = at + got.length;
  }
  return starts;
}

export type MergeResult = { state: StreamState } | { gap: StreamName };

/** Append *batch* (starting at *starts*) to *state*, returning a new state; the input is not modified. Streams this
 *  client doesn't know are ignored. */
export function merge(state: StreamState, starts: Cursors, batch: Partial<StreamItems>): MergeResult {
  const items = { ...state.items };
  const cursors = { ...state.cursors };
  for (const name of STREAM_NAMES) {
    const got = batch[name];
    if (!got) continue;
    const start = starts[name] ?? cursors[name];
    if (start > cursors[name]) return { gap: name };
    const fresh = got.slice(cursors[name] - start);
    if (!fresh.length) continue;
    append(items, name, fresh);
    cursors[name] += fresh.length;
  }
  return { state: { items, cursors } };
}

/** True when the server's cursors (from `hello`) differ from the client's, so the snapshot must be refetched. */
export function outOfSync(server: Cursors, client: Record<StreamName, number>): boolean {
  return STREAM_NAMES.some((n) => (server[n] ?? 0) !== (client[n] ?? 0));
}

function cap<K extends StreamName>(name: K, items: StreamItems[K]): StreamItems[K] {
  const keep = CAPS[name];
  // slice keeps the element type; TypeScript cannot carry K through the union's slice signatures.
  return (keep != null && items.length > keep ? items.slice(items.length - keep) : items) as StreamItems[K];
}

function append<K extends StreamName>(items: StreamItems, name: K, fresh: StreamItems[K]): void {
  // Both arrays are of stream K's rows; TypeScript cannot carry K through the union's concat signatures.
  set(items, name, cap(name, [...items[name], ...fresh] as StreamItems[K]));
}

function set<K extends StreamName>(items: StreamItems, name: K, rows: StreamItems[K]): void {
  items[name] = rows;
}
