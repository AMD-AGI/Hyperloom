// SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// The server sends a text artifact as whole lines (docs/inspector/README.md, "Artifacts"): a window asked for at an
// offset inside a line starts at that line's beginning, before the offset.

/** A window of a text artifact as `/api/artifact` sends it: bytes `start` to `end` of the file. */
export interface TextWindow {
  text?: string;
  start?: number;
  end?: number;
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
