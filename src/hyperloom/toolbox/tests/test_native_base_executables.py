# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A session whose framework is built from its pinned checkout measures its base on that build, as every candidate is
measured on its own, never on whatever ``PATH`` finds; built over the real store, planner and build runner child with
a stand-in llama.cpp compile."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from hyperloom.measure.farm import BASE_BINS_ENV
from hyperloom.measure.jit.native.config import BuildStoreConfigError
from hyperloom.measure.runner.native import recipes as recipes_module
from hyperloom.measure.runner.native.session import NativeBuildSession
from hyperloom.measure.tests import _native_llamacpp as stand_in
from hyperloom.measure.tests._native_llamacpp import SOURCE, llama_checkout, stand_in_session
from hyperloom.toolbox.native_builds import base_bins_env, base_executables


@pytest.fixture()
def session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> NativeBuildSession:
    monkeypatch.setitem(
        recipes_module.RECIPE_FACTORIES, "llamacpp", f"{stand_in.__name__}:{stand_in.stand_in_recipe.__name__}"
    )
    return stand_in_session(tmp_path / "session", llama_checkout(tmp_path / "llama.cpp"))


def test_the_base_build_of_a_pinned_checkout_is_laid_for_every_test_to_run(
    tmp_path: Path, session: NativeBuildSession
) -> None:
    laid = base_executables(session, tmp_path / "farms")

    assert len(laid) == 1 and laid[0].is_relative_to(tmp_path / "farms")
    assert os.access(laid[0] / "llama-server", os.X_OK)
    assert base_executables(session, tmp_path / "farms") == laid


def test_a_runner_is_named_the_directories_of_the_base_builds(tmp_path: Path, session: NativeBuildSession) -> None:
    laid = base_executables(session, tmp_path / "farms")

    env = base_bins_env(SimpleNamespace(session=session), tmp_path / "farms")  # type: ignore[arg-type]

    assert env == {BASE_BINS_ENV: os.pathsep.join(map(str, laid))}


def test_a_base_that_does_not_build_stops_the_toolbox(tmp_path: Path, session: NativeBuildSession) -> None:
    sources = session.planner.site.sources / "llamacpp" / session.planner.site.commits["llamacpp"]
    (sources / SOURCE).write_text("#error\n")

    with pytest.raises(BuildStoreConfigError, match="llamacpp .* did not build"):
        base_executables(session, tmp_path / "farms")
