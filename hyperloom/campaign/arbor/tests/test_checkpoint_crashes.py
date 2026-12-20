# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""A checkpoint write cut at each of its steps (arbor/checkpoints.py ``write``): whatever step the process dies at, the
checkpoint the session names (``LATEST``) is whole, every manifest under a real name is whole, and the next write goes
on as if nothing happened.

A write stores its objects (each a rename of a temporary file into place), then the manifest, then ``LATEST``. The
run's death is a rename that raises. Each cut point gets a fresh copy of the same session, so the store's objects from
one attempt do not shorten the next (objects are named by their content and stored once)."""

from __future__ import annotations

import json
import os
import shutil

from arbor import checkpoints
from arbor.tests.test_checkpoints import campaign  # noqa: F401 - the fixture


class Died(BaseException):
    """The process's death at a rename: a BaseException, so no ``except Exception`` on the way catches it."""


def _write_dying_at(monkeypatch, config, session, iteration, at: int) -> bool:
    """``write``, the process dying at its ``at``-th rename; False when the write made fewer renames than that."""
    real, seen = os.replace, [0]

    def dying(src, dst):
        seen[0] += 1
        if seen[0] == at:
            raise Died(f"the run died at rename {at} ({os.path.basename(str(dst))})")
        return real(src, dst)
    monkeypatch.setattr(checkpoints.os, "replace", dying)
    try:
        checkpoints.write(checkpoints.Of(config, session), iteration)
        return False
    except Died:
        return True
    finally:
        monkeypatch.setattr(checkpoints.os, "replace", real)


def _manifests_whole(session) -> list[str]:
    bad = []
    for path in sorted((session / "checkpoints").glob("[0-9][0-9][0-9][0-9].json")):
        doc = json.loads(path.read_text(encoding="utf-8"))
        if doc.get("id") != checkpoints.digest_of(doc):
            bad.append(path.name)
    return bad


def test_a_write_cut_at_any_rename_leaves_latest_naming_a_whole_checkpoint(campaign, monkeypatch,
                                                                           tmp_path):
    repo, session, config = campaign
    checkpoints.write(checkpoints.Of(config, session), 1)
    (session / "iter_3").mkdir()
    (session / "session.json").write_text(json.dumps({"iteration": 3, "lessons": [{"iteration": 3}]}))

    cuts = 0
    for at in range(1, 200):
        copy = tmp_path / f"cut-{at}"
        shutil.copytree(session, copy)
        cfg = dict(config, session_root=str(copy))
        if not _write_dying_at(monkeypatch, cfg, copy, 3, at):
            break                                              # the write made fewer renames: every cut was tried
        cuts += 1
        number, _doc, problems = checkpoints.verify(copy)
        assert (number, problems) == (1, []), f"cut at rename {at}: LATEST names {number}, {problems}"
        assert _manifests_whole(copy) == [], f"cut at rename {at}: a partial manifest under a real name"

        checkpoints.write(checkpoints.Of(cfg, copy), 3)                        # the restarted run writes it again
        number, doc, problems = checkpoints.verify(copy)
        assert (number, problems) == (3, []), f"after the cut at rename {at}: {problems}"
        stored = checkpoints._get(copy / "checkpoints" / "objects", doc["state"]["session.json"])
        assert json.loads(stored)["iteration"] == 3
    assert cuts >= 3, f"objects, the manifest and LATEST: {cuts} renames"


def test_the_manifest_is_in_place_before_latest_names_it(campaign, monkeypatch):
    """The order itself: a reader that follows LATEST never finds a number without its manifest."""
    repo, session, config = campaign
    order: list[str] = []
    real = os.replace

    def noting(src, dst):
        order.append(os.path.basename(str(dst)))
        return real(src, dst)
    monkeypatch.setattr(checkpoints.os, "replace", noting)
    checkpoints.write(checkpoints.Of(config, session), 2)
    monkeypatch.setattr(checkpoints.os, "replace", real)
    assert order[-2:] == ["0002.json", "LATEST"], order
    objects = [i for i, name in enumerate(order) if len(name) == 64]
    assert objects and max(objects) < order.index("0002.json"), "every object is in place before the manifest"
