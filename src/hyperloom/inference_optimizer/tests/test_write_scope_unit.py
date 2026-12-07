# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The two ways a declared write boundary could widen on its own, and the refusals that stop them."""

from __future__ import annotations

from argparse import Namespace
import os

import pytest

from hyperloom.inference_optimizer.write_scope import (
    READABLE_ENV,
    WRITABLE_ENV,
    decode_paths,
    encode_paths,
    path_is_writable,
    refuse_write,
    scope_instructions,
    write_scope,
)


def _args(**kw):
    defaults = {
        "framework_path": None,
        "benchmark_scripts_dir": None,
        "allowed_write_path": None,
        "extra_read_path": None,
    }
    defaults.update(kw)
    return Namespace(**defaults)


class TestAMalformedDeclaration:
    """A declaration that will not parse has to narrow to deny-all, never widen to no boundary."""

    def test_every_write_is_refused(self, monkeypatch, tmp_path):
        monkeypatch.setenv(WRITABLE_ENV, str(tmp_path))  # a bare path, not the JSON array
        monkeypatch.delenv(READABLE_ENV, raising=False)

        assert decode_paths(os.environ[WRITABLE_ENV]) is None
        assert not path_is_writable(tmp_path / "anything.py")
        assert refuse_write(tmp_path / "anything.py") is not None

    def test_the_refusal_names_the_variable_rather_than_a_path(self, monkeypatch, tmp_path):
        """A placeholder path in the message would send an operator hunting for a directory
        that was never declared and does not exist."""
        monkeypatch.setenv(WRITABLE_ENV, "{}")
        monkeypatch.delenv(READABLE_ENV, raising=False)

        refusal = refuse_write(tmp_path / "anything.py")

        assert WRITABLE_ENV in refusal
        assert "nonexistent" not in refusal

    def test_agents_are_told_the_declaration_is_broken_and_shown_no_path(self, monkeypatch):
        monkeypatch.setenv(WRITABLE_ENV, "not json at all")
        monkeypatch.delenv(READABLE_ENV, raising=False)

        assert WRITABLE_ENV in scope_instructions()
        assert "You may modify only these paths" not in scope_instructions()

    def test_nothing_is_archived_for_a_resume_to_restore(self, monkeypatch):
        from hyperloom.inference_optimizer.cli.session_setup import _persist_operator_supplied_paths
        from hyperloom.orchestrator.state.shared_state import SharedState

        monkeypatch.setenv(WRITABLE_ENV, "[1, 2]")
        monkeypatch.setenv(READABLE_ENV, "")
        state = SharedState(session_id="s", framework="sglang")

        _persist_operator_supplied_paths(state)

        assert state.allowed_write_paths == ()

    def test_launch_refuses_it_rather_than_starting_a_run_that_can_keep_nothing(self, monkeypatch):
        """Caught at launch so the deny-all state above is only ever reachable by corrupting
        the environment after the run has started."""
        from hyperloom.inference_optimizer.cli.session_setup import _apply_operator_supplied_paths

        monkeypatch.setenv(WRITABLE_ENV, "['single quotes are not json']")
        monkeypatch.setenv(READABLE_ENV, "")

        with pytest.raises(SystemExit) as exc:
            _apply_operator_supplied_paths(_args(), "sglang")
        assert exc.value.code == 2


class TestADeclaredFile:
    """Containment belongs to directories; a declared file permits only itself."""

    def test_a_sibling_is_refused(self, monkeypatch, tmp_path):
        module = tmp_path / "mod.py"
        module.write_text("x = 1\n", encoding="utf-8")
        monkeypatch.setenv(WRITABLE_ENV, encode_paths([module]))
        monkeypatch.delenv(READABLE_ENV, raising=False)

        assert path_is_writable(module)
        assert not path_is_writable(tmp_path / "helper.py")

    def test_it_does_not_become_a_tree_when_a_directory_of_that_name_appears(self, monkeypatch, tmp_path):
        """The kind is fixed when the boundary is declared. Re-deciding it from the filesystem
        at each check would let anything that creates the directory widen its own boundary."""
        module = tmp_path / "mod.py"
        module.write_text("x = 1\n", encoding="utf-8")
        monkeypatch.setenv(WRITABLE_ENV, encode_paths([module]))
        monkeypatch.delenv(READABLE_ENV, raising=False)

        module.unlink()
        module.mkdir()

        assert not path_is_writable(module / "smuggled.py")

    def test_a_path_that_does_not_exist_yet_is_treated_as_a_file(self, monkeypatch, tmp_path):
        absent = tmp_path / "written_later.py"
        monkeypatch.setenv(WRITABLE_ENV, encode_paths([absent]))
        monkeypatch.delenv(READABLE_ENV, raising=False)

        assert path_is_writable(absent)
        assert not path_is_writable(absent / "child.py")


class TestADeclaredDirectory:
    def test_anything_under_it_is_permitted(self, monkeypatch, tmp_path):
        tree = tmp_path / "optimization"
        (tree / "nested").mkdir(parents=True)
        monkeypatch.setenv(WRITABLE_ENV, encode_paths([tree]))
        monkeypatch.delenv(READABLE_ENV, raising=False)

        assert path_is_writable(tree / "nested" / "mod.py")
        assert not path_is_writable(tmp_path / "outside.py")

    def test_the_declaration_survives_a_resume_re_encoding_it(self, monkeypatch, tmp_path):
        """A resume re-encodes what it archived, so the archived form has to say which
        entries were directories."""
        tree = tmp_path / "optimization"
        tree.mkdir()
        monkeypatch.setenv(WRITABLE_ENV, encode_paths([tree]))
        monkeypatch.delenv(READABLE_ENV, raising=False)
        archived = decode_paths(os.environ[WRITABLE_ENV])

        monkeypatch.setenv(WRITABLE_ENV, encode_paths(archived))

        assert path_is_writable(tree / "mod.py")


def test_an_extra_read_path_without_a_boundary_is_refused_rather_than_ignored(monkeypatch, tmp_path):
    """It is consulted only for a session that declares a boundary, so on its own it would be
    accepted at launch and then silently do nothing."""
    from hyperloom.inference_optimizer.cli.session_setup import _apply_operator_supplied_paths

    read_dir = tmp_path / "read"
    read_dir.mkdir()
    monkeypatch.setenv(WRITABLE_ENV, "")
    monkeypatch.setenv(READABLE_ENV, "")

    with pytest.raises(SystemExit) as exc:
        _apply_operator_supplied_paths(_args(extra_read_path=[str(read_dir)]), "sglang")
    assert exc.value.code == 2


def test_an_extra_read_path_alongside_a_boundary_is_accepted(monkeypatch, tmp_path):
    from hyperloom.inference_optimizer.cli.session_setup import _apply_operator_supplied_paths

    read_dir = tmp_path / "read"
    read_dir.mkdir()
    write_dir = tmp_path / "write"
    write_dir.mkdir()
    monkeypatch.setenv(WRITABLE_ENV, "")
    monkeypatch.setenv(READABLE_ENV, "")

    _apply_operator_supplied_paths(
        _args(allowed_write_path=[str(write_dir)], extra_read_path=[str(read_dir)]), "sglang"
    )

    scope = write_scope()
    assert scope is not None and not scope.malformed
    assert path_is_writable(write_dir / "mod.py")
