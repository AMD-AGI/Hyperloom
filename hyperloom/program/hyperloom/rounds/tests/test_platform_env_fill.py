# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The default table's platform switches reach a point whose base launch came from a recipe that left them out, and
not one whose base is the operator's own file."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest
import yaml

from hyperloom.launch.frozen_base import ServerBase, server_base
from hyperloom.launch.tests._frozen_base import session_base
from hyperloom.rounds.tests._baseline_fakes import write_benchmark_yaml
from hyperloom.rounds.workload import workload_envs
from hyperloom.rounds.workload.workload_envs import (
    BenchmarkTarget,
    LaunchLayer,
    MaterializeOptions,
    WorkloadShape,
    materialize_config_with_envs,
)
from hyperloom.tests.session_fixtures import MI325X_CARD, MI355X_CARD, publish_card
from hyperloom_common.gpu_card import SESSION_CARD_ENV, GpuCard
from inference_suite.contracts import ImageFacts, LaunchSource, SourceKind, VersionBasis

_VLLM_AITER = "VLLM_ROCM_USE_AITER"
_SGLANG_AITER = "SGLANG_USE_AITER"
_SGLANG_MLA_PERSIST = "SGLANG_AITER_MLA_PERSIST"
_W7900_CARD = GpuCard("AMD Radeon PRO W7900", "7448", "gfx1100", 96, 49136, 864.0, 2495)
_OPERATORS_FILE = LaunchSource(kind=SourceKind.USER_FILE, path="launch.sh", files={"launch.sh": "c" * 64})
_NO_IMAGE = ImageFacts(run=None, recipe=None, framework_version=None, version_basis=VersionBasis.NOT_APPLICABLE)
_COOKBOOK = LaunchSource(kind=SourceKind.SGLANG_COOKBOOK)
_COOKBOOK_IMAGE = ImageFacts(
    run=None,
    recipe="lmsysorg/sglang:v0.5.23-rocm700-mi35x",
    framework_version="0.5.23",
    version_basis=VersionBasis.TAG,
)


@pytest.fixture(autouse=True)
def _hermetic(monkeypatch: pytest.MonkeyPatch) -> None:
    """A gfx950 card, aiter importable, a launch environment naming no switch and no ambient workload env."""
    publish_card(monkeypatch, MI355X_CARD)
    monkeypatch.setattr(workload_envs, "resolve_package_root", lambda: Path("/opt/aiter"))
    monkeypatch.setattr(workload_envs, "launch_environ", dict)
    for key in (
        "CONC",
        "ISL",
        "OSL",
        "MAX_MODEL_LEN",
        "TP",
        "RANDOM_RANGE_RATIO",
        "ROCR_VISIBLE_DEVICES",
        "PRECISION",
        "RUN_EVAL",
        "FRAMEWORK",
        _VLLM_AITER,
        _SGLANG_AITER,
        _SGLANG_MLA_PERSIST,
    ):
        monkeypatch.delenv(key, raising=False)


def _envs(
    tmp_path: Path,
    *,
    framework: str = "vllm",
    extra_envs: dict[str, str] | None = None,
    server_base: ServerBase | None = None,
) -> dict:
    base = tmp_path / "base.yaml"
    write_benchmark_yaml(base, framework=framework, benchmark_script=None)
    out = tmp_path / "out"
    out.mkdir()
    materialized = materialize_config_with_envs(
        base,
        out,
        launch=LaunchLayer(extra_envs=extra_envs),
        target=BenchmarkTarget(),
        options=MaterializeOptions(shape=WorkloadShape(), server_base=server_base),
    )
    return yaml.safe_load(materialized.read_text())["benchmark"]["envs"]


def _sglang_base_from(source: LaunchSource, image: ImageFacts) -> ServerBase:
    """The server half of an SGLang base with no env, resolved from ``source``."""
    return server_base(dataclasses.replace(session_base(), source=source, image=image))


def test_a_vllm_point_on_gfx950_runs_with_aiter_when_its_recipe_names_no_switch(tmp_path: Path) -> None:
    assert _envs(tmp_path)[_VLLM_AITER] == "1"


def test_a_switch_the_caller_sets_is_kept(tmp_path: Path) -> None:
    assert _envs(tmp_path, extra_envs={_VLLM_AITER: "0"})[_VLLM_AITER] == "0"


def test_a_switch_the_base_launch_sets_is_kept(tmp_path: Path) -> None:
    assert _envs(tmp_path, server_base=ServerBase(env={_VLLM_AITER: "0"}))[_VLLM_AITER] == "0"


def test_a_base_from_the_operators_own_file_runs_as_written(tmp_path: Path) -> None:
    envs = _envs(tmp_path, framework="sglang", server_base=_sglang_base_from(_OPERATORS_FILE, _NO_IMAGE))

    assert _SGLANG_AITER not in envs


def test_a_base_from_a_recipe_source_gets_the_switch_it_leaves_out(tmp_path: Path) -> None:
    envs = _envs(tmp_path, framework="sglang", server_base=_sglang_base_from(_COOKBOOK, _COOKBOOK_IMAGE))

    assert envs[_SGLANG_AITER] == "1"


def test_a_switch_the_server_inherits_from_the_launch_environment_is_left_to_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(workload_envs, "launch_environ", lambda: {_VLLM_AITER: "0"})

    assert _VLLM_AITER not in _envs(tmp_path)


def test_a_switch_only_this_process_set_since_its_launch_does_not_stop_the_fill(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A value the command line loaded from ``.env`` into ``os.environ`` never reaches a runner."""
    monkeypatch.setenv(_VLLM_AITER, "0")

    assert _envs(tmp_path)[_VLLM_AITER] == "1"


def test_aiter_is_not_switched_on_where_it_is_not_importable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(workload_envs, "resolve_package_root", lambda: None)

    assert _VLLM_AITER not in _envs(tmp_path)


def test_an_sglang_point_on_gfx950_gets_the_rows_switch(tmp_path: Path) -> None:
    envs = _envs(tmp_path, framework="sglang")

    assert envs[_SGLANG_AITER] == "1"
    assert _SGLANG_MLA_PERSIST not in envs


def test_an_sglang_point_on_gfx942_gets_every_switch_of_its_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    publish_card(monkeypatch, MI325X_CARD)

    envs = _envs(tmp_path, framework="sglang")

    assert (envs[_SGLANG_AITER], envs[_SGLANG_MLA_PERSIST]) == ("1", "1")


def test_a_switch_that_turns_aiter_off_needs_no_aiter(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    publish_card(monkeypatch, _W7900_CARD)
    monkeypatch.setattr(workload_envs, "resolve_package_root", lambda: None)

    assert _envs(tmp_path, framework="sglang")[_SGLANG_AITER] == "0"


def test_nothing_is_filled_without_a_session_card(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(SESSION_CARD_ENV)

    assert _VLLM_AITER not in _envs(tmp_path)


def test_nothing_is_filled_from_a_row_with_no_env(tmp_path: Path) -> None:
    envs = _envs(tmp_path, framework="atom")

    assert not {_VLLM_AITER, _SGLANG_AITER, _SGLANG_MLA_PERSIST} & set(envs)
