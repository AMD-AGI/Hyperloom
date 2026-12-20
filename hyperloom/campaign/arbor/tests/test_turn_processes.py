# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Which processes a turn left, and the order they are stopped in (arbor/execute/turns.py ``leftovers``, ``stop``), on a
fake ``/proc``: the harness ends only this user's processes that carry this turn's own tag, and it sends SIGTERM to
a tree's roots before what they started. A slip here stops another user's work, or another turn's, on a shared node
(the review's rule KILL). test_turn_leftovers.py runs real processes through a whole turn; three one-line moves of
these lines passed it (a mutation probe)."""

from __future__ import annotations

import os

from arbor.execute import turns


def _proc(root, pid: int, env: dict[str, str]) -> None:
    d = root / str(pid)
    d.mkdir(parents=True)
    (d / "environ").write_bytes(b"\0".join(f"{k}={v}".encode() for k, v in env.items()) + b"\0")


def test_the_turn_s_leftovers_are_this_user_s_processes_with_its_own_tag(tmp_path):
    _proc(tmp_path, 101, {turns.TURN_ENV: "agent-1", "PATH": "/bin"})
    _proc(tmp_path, 102, {turns.TURN_ENV: "agent-10"})              # another turn, whose tag starts the same
    _proc(tmp_path, 103, {"PATH": "/bin"})                          # no tag
    _proc(tmp_path, os.getpid(), {turns.TURN_ENV: "agent-1"})       # the harness itself
    (tmp_path / "self").mkdir()                                     # not a process
    assert turns.leftovers("agent-1", proc=tmp_path) == [101]
    assert turns.leftovers("agent-1", proc=tmp_path, prefix=True) == [101, 102], "with prefix, every tag it starts"


def test_another_user_s_processes_are_never_the_turn_s(tmp_path, monkeypatch):
    _proc(tmp_path, 101, {turns.TURN_ENV: "agent-1"})
    other = os.getuid() + 1
    monkeypatch.setattr(turns.os, "getuid", lambda: other)            # the files are another user's now
    assert turns.leftovers("agent-1", proc=tmp_path) == []


def test_a_tree_s_roots_are_stopped_before_what_they_started(monkeypatch):
    parent = {10: 1, 11: 10, 12: 11, 20: 1}             # 10 -> 11 -> 12, and 20 alone
    alive = set(parent)
    sent: list[list[int]] = []

    def term(pids):
        sent.append(sorted(pids))
        alive.difference_update(p for p in pids if p != 12)   # 12 does not act on SIGTERM
        if 10 in pids:
            alive.discard(11)                                  # 10's end takes 11 with it; 12 outlives both
        return list(pids)
    monkeypatch.setattr(turns, "_parent", parent.get)
    monkeypatch.setattr(turns, "_term", term)
    monkeypatch.setattr(turns, "_running", lambda pid: pid in alive)
    monkeypatch.setattr(turns, "_wait", lambda pids, grace: None)

    signalled, left = turns.stop([12, 11, 10, 20], grace=0)
    assert sent[0] == [10, 20], "the roots first: a root's end may take its children with it"
    assert sent[1] == [12], "then what is still running"
    assert signalled == [10, 12, 20] and left == [12]
