// SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// The server sends a text artifact as whole lines (docs/inspector/README.md, "Artifacts"): a window asked for at an
// offset inside a line starts at that line's beginning, before the offset.

import { ApiError } from "../api";

/** A window of a text artifact as `/api/artifact` sends it: bytes `start` to `end` of the file's `size`; `note` says
 *  why it is not what was asked for. */
export interface TextWindow {
  text?: string;
  start?: number;
  end?: number;
  size?: number;
  note?: string;
}

/**
 * *held*, the text up to byte *heldEnd*, continued by *text*, a window that starts at byte *start*. From *start* on,
 * the window replaces what was held: it starts before *heldEnd* only at the beginning of the line holding that byte,
 * which is the last, partial line of *held* (every window starts at a line's beginning).
 */
export function continueText(held: string, heldEnd: number, start: number, text: string): string {
  if (start >= heldEnd) return held + text;
  return held.slice(0, held.lastIndexOf("\n") + 1) + text;
}

/**
 * The text of a followed artifact and the byte it ends at, which change together: the next window is asked for at
 * `end`, so following again after a pause continues from what is shown instead of repeating it.
 */
export class TextTail {
  private constructor(
    readonly text: string,
    readonly end: number,
  ) {}

  static of(first: TextWindow): TextTail {
    return new TextTail(first.text ?? "", first.end ?? 0);
  }

  /** This tail continued by *more*, a window asked for at `end`. */
  extend(more: TextWindow): TextTail {
    if (!more.text) return this;
    return new TextTail(continueText(this.text, this.end, more.start ?? this.end, more.text), more.end ?? this.end);
  }
}

/** What one poll of a followed artifact brought. */
export interface Poll<W> {
  tail: TextTail;
  /** The window `tail` starts afresh from; null when it goes on from the text held. */
  restart: W | null;
  /** Why the file's next text is not shown; "" when it is, or there is none yet. */
  blocked: string;
}

/**
 * Asks *read* for what follows *tail*. An answer that ends before the byte asked for comes from a shorter file, as when
 * a specialist's next launch starts a new log under the same name: its tail is read afresh. A read that fails keeps
 * *tail*, for the next poll to try again.
 */
export async function pollTail<W extends TextWindow>(
  tail: TextTail,
  read: (offset?: number) => Promise<W>,
): Promise<Poll<W>> {
  try {
    const more = await read(tail.end);
    const end = more.end ?? tail.end;
    if (end < tail.end) {
      const restart = await read();
      return { tail: TextTail.of(restart), restart, blocked: "" };
    }
    // No text before the end of the file: the server refused the next line.
    const refused = !more.text && end < (more.size ?? end);
    return { tail: tail.extend(more), restart: null, blocked: (refused && more.note) || "" };
  } catch (e) {
    if (e instanceof ApiError && e.status === 404) return { tail, restart: null, blocked: "waiting for the file" };
    const why = e instanceof Error ? e.message : String(e);
    return { tail, restart: null, blocked: `cannot read the file, trying again: ${why}` };
  }
}
