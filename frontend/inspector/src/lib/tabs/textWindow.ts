// SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// The server sends a text artifact as whole lines (docs/inspector/README.md, "Artifacts"): a window asked for at an
// offset inside a line starts at that line's beginning, before the offset.

/**
 * *held*, the text up to byte *heldEnd*, continued by *text*, a window that starts at byte *start*. From *start* on,
 * the window replaces what was held: it starts before *heldEnd* only at the beginning of the line holding that byte,
 * which is the last, partial line of *held* (every window starts at a line's beginning).
 */
export function continueText(held: string, heldEnd: number, start: number, text: string): string {
  if (start >= heldEnd) return held + text;
  return held.slice(0, held.lastIndexOf("\n") + 1) + text;
}
