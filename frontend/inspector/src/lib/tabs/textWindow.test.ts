// SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

import { describe, expect, it } from "vitest";
import { ApiError } from "../api";
import { continueText, pollTail, TextTail, type TextWindow } from "./textWindow";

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

describe("pollTail", () => {
  const held = TextTail.of({ start: 0, end: 4, text: "a\nb\n" });
  /** The server over a file that holds *file*: whole lines from the offset, which it holds inside the file. */
  const serve =
    (file: string) =>
    async (offset = 0): Promise<TextWindow> => {
      const start = Math.min(offset, file.length);
      return { start, end: file.length, size: file.length, text: file.slice(start) };
    };

  it("appends what the file has grown by", async () => {
    const got = await pollTail(held, serve("a\nb\nc\n"));
    expect(got).toMatchObject({ tail: { text: "a\nb\nc\n", end: 6 }, restart: null, blocked: "" });
    expect(await pollTail(got.tail, serve("a\nb\nc\n"))).toEqual(got);
  });

  it("reads a file that got shorter afresh, and goes on from there", async () => {
    const got = await pollTail(held, serve("X\n"));
    expect(got).toMatchObject({ tail: { text: "X\n", end: 2 }, restart: { size: 2, text: "X\n" }, blocked: "" });
    expect((await pollTail(got.tail, serve("X\nY\n"))).tail.text).toBe("X\nY\n");
    expect((await pollTail(held, serve(""))).tail).toMatchObject({ text: "", end: 0 });
  });

  it("keeps the text over a poll that fails, says why, and recovers at the next", async () => {
    const failing = (e: Error) => () => Promise.reject(e);
    const missing = await pollTail(held, failing(new ApiError("no such file", 404)));
    expect(missing).toEqual({ tail: held, restart: null, blocked: "waiting for the file" });
    expect((await pollTail(held, failing(new TypeError("Failed to fetch")))).blocked).toMatch(/Failed to fetch$/);
    expect(await pollTail(missing.tail, serve("a\nb\nc\n"))).toMatchObject({ tail: { end: 6 }, blocked: "" });
  });

  it("gives the server's note when it refuses the next line, not for a window that starts early", async () => {
    const answers = (w: TextWindow) => async () => w;
    const refused = { start: 4, end: 4, size: 900, text: "", note: "too long" };
    expect(await pollTail(held, answers(refused))).toEqual({ tail: held, restart: null, blocked: "too long" });
    const early = { start: 2, end: 6, size: 6, text: "b\nc\n", note: "starts at byte 2" };
    expect((await pollTail(held, answers(early))).blocked).toBe("");
  });
});
