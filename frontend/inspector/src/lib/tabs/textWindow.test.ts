// SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

import { describe, expect, it } from "vitest";
import { continueText, TextTail } from "./textWindow";

describe("continueText", () => {
  it("appends a window that starts where the held text ends", () => {
    expect(continueText("a\nb\n", 4, 4, "c\n")).toBe("a\nb\nc\n");
  });

  it("replaces the partial last line by a window that starts at its beginning", () => {
    expect(continueText("a\nbb", 4, 2, "bbb\nc\n")).toBe("a\nbbb\nc\n");
    expect(continueText("bb", 2, 0, "bbb\n")).toBe("bbb\n");
  });
});

describe("TextTail", () => {
  // A log that has grown to `file` since the viewer first read its first four bytes; the server answers a window
  // asked for at `offset` with every byte from there on.
  const file = "a\nb\nc\n";
  const window = (offset: number) => ({ start: offset, end: file.length, text: file.slice(offset) });

  it("continues from where it ends, so following off and on again repeats nothing", () => {
    let tail = TextTail.of({ start: 0, end: 4, text: "a\nb\n" });
    tail = tail.extend(window(tail.end));
    expect(tail.text).toBe(file);
    // Follow off, then on: the next poll asks from the tail's own end.
    tail = tail.extend(window(tail.end));
    expect(tail.text).toBe(file);
    expect(tail.end).toBe(file.length);
  });

  it("keeps itself when a poll brings nothing new", () => {
    const tail = TextTail.of({ start: 0, end: 6, text: file });
    expect(tail.extend({ start: 6, end: 6, text: "" })).toBe(tail);
  });
});
