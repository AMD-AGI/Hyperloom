# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A kernel-knob sweep's builds over the real store, planner and build runner child, with a stand-in llama.cpp
compile: each patch is built over the pinned commit and its executables are laid once below the sweep's root."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest

from hyperloom.measure.runner.native import recipes as recipes_module
from hyperloom.measure.runner.native import session_builds
from hyperloom.measure.runner.native.session import BuildStatus
from hyperloom.measure.runner.native.session_builds import SessionNativeBuilds
from hyperloom.measure.tests import _native_llamacpp as stand_in
from hyperloom.measure.tests._native_llamacpp import SOURCE, git, llama_checkout, stand_in_session


@pytest.fixture()
def tunes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SessionNativeBuilds:
    monkeypatch.setitem(
        recipes_module.RECIPE_FACTORIES, "llamacpp", f"{stand_in.__name__}:{stand_in.stand_in_recipe.__name__}"
    )
    checkout = llama_checkout(tmp_path / "llama.cpp")
    return SessionNativeBuilds(tmp_path / "sweep", "llamacpp", stand_in_session(tmp_path / "session", checkout))


def _server(directory: Path) -> bytes:
    return (directory / "llama-server").read_bytes()


def test_a_sweep_builds_patches_over_the_base_laid_below_its_own_root(
    tmp_path: Path, tunes: SessionNativeBuilds
) -> None:
    base_source = git(tmp_path / "llama.cpp", "show", f"HEAD:{SOURCE}") + "\n"

    changed = tunes.build_patch(
        f"diff --git a/{SOURCE} b/{SOURCE}\n--- a/{SOURCE}\n+++ b/{SOURCE}\n@@ -1 +1 @@\n-{base_source}+int a = 7;\n".encode()
    )
    base = tunes.build_patch(b"")

    assert tunes.read_upstream(SOURCE) == base_source
    assert base.status is changed.status is BuildStatus.BUILT
    assert base.bin.is_relative_to(tmp_path / "sweep" / "farms")
    assert changed.bin.is_relative_to(tmp_path / "sweep" / "farms")
    assert _server(changed.bin) != _server(base.bin)


def test_a_patch_that_does_not_compile_is_its_compile_error_and_lays_nothing(tunes: SessionNativeBuilds) -> None:
    base_source = tunes.read_upstream(SOURCE)

    failed = tunes.build_patch(
        f"diff --git a/{SOURCE} b/{SOURCE}\n--- a/{SOURCE}\n+++ b/{SOURCE}\n@@ -1 +1 @@\n-{base_source}+#error\n".encode()
    )

    assert (failed.status, failed.bin) == (BuildStatus.COMPILE_ERROR, None)
    assert "the compile exited 1" in failed.detail


def test_a_patch_no_build_of_the_component_takes_is_its_compile_error_and_has_no_key(
    tunes: SessionNativeBuilds,
) -> None:
    path = "tools/llama-bench/x.cpp"
    added = f"diff --git a/{path} b/{path}\nnew file mode 100644\n--- /dev/null\n+++ b/{path}\n@@ -0,0 +1 @@\n+int x;\n"

    refused = tunes.build_patch(added.encode())

    assert (refused.status, refused.key, refused.bin) == (BuildStatus.COMPILE_ERROR, "", None)
    assert f"{path!r} is outside the checkout's sections" in refused.detail


def test_a_build_whose_executables_cannot_be_laid_is_the_machines_failure(
    tunes: SessionNativeBuilds, monkeypatch: pytest.MonkeyPatch
) -> None:
    farms = tunes.root / "farms"
    key = tunes.build_patch(b"").key
    shutil.rmtree(farms / key)
    (farms / key).write_text("not a farm")

    in_the_way = tunes.build_patch(b"")

    assert (in_the_way.status, in_the_way.key, in_the_way.bin) == (BuildStatus.INFRA, key, None)
    assert in_the_way.detail.startswith("the build cannot be laid: [Errno 20] Not a directory")

    (farms / key).unlink()
    monkeypatch.setattr(session_builds, "build_farm", lambda roots, staged, **how: None)
    nothing = tunes.build_patch(b"")

    assert (nothing.status, nothing.bin) == (BuildStatus.INFRA, None)
    assert nothing.detail == f"the build cannot be laid: the llamacpp build {key} laid no executables of its own"


def test_a_build_another_caller_laid_while_this_one_staged_it_is_that_copy_and_the_staged_one_is_gone(
    tunes: SessionNativeBuilds, monkeypatch: pytest.MonkeyPatch
) -> None:
    farms = tunes.root / "farms"
    key = tunes.build_patch(b"").key
    shutil.rmtree(farms / key)
    build_farm = session_builds.build_farm

    def staged_after_another_laid(roots, staged: Path, **how):
        farm = build_farm(roots, staged, **how)
        shutil.copytree(staged, farms / key)
        return farm

    monkeypatch.setattr(session_builds, "build_farm", staged_after_another_laid)

    base = tunes.build_patch(b"")

    assert base.status is BuildStatus.BUILT
    assert base.bin == farms / key / "llamacpp" / "bin" and os.access(base.bin / "llama-server", os.X_OK)
    assert [entry.name for entry in farms.iterdir()] == [key]
