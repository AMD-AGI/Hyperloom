# SPDX-FileCopyrightText: 2025 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests for the attempt-runtime provision-stage wiring in integrate_patch."""

from __future__ import annotations


import pytest
import yaml

from hyperloom.rounds.grid.grid_runner import GridVariant, build_variant_yaml, GridRecipe
from hyperloom.rounds.runtime_environment import apply_runtime_override
from hyperloom.build_runtime.stack_actions import (
    FrameworkRuntime,
)


@pytest.fixture(autouse=True)
def _neutralize_disk_preflight(monkeypatch):
    """Stop the real disk_preflight from leaking the runner's free-space into these tests."""
    import hyperloom.agents.framework.isolation as iso
    from hyperloom.build_runtime import adapters

    def forbidden(*_args, **_kwargs):
        pytest.fail("runtime acquisition must be stubbed by the test")

    monkeypatch.setattr(iso, "disk_preflight", lambda *_a, **_k: None)
    real_get_adapter = adapters.get_adapter

    def metadata_adapter(framework, **kwargs):
        kwargs["run"] = forbidden
        adapter = real_get_adapter(framework, **kwargs)
        monkeypatch.setattr(adapter, "provision", forbidden)
        return adapter

    monkeypatch.setattr(adapters, "get_adapter", metadata_adapter)


# provision stage: which rounds acquire a runtime at all


# provision ok / fail


# apply stage: an acquired runtime is itself the round's change


# decision gate: runtime lands in materialized YAML, not os.environ


def test_provisioned_runtime_lands_in_yaml_not_process_env(tmp_path, monkeypatch):
    import os

    venv = str(tmp_path / "attempt" / "venv")
    runtime = FrameworkRuntime(bin_path=f"{venv}/bin", python_path=f"{venv}/bin/python", venv_root=venv)

    base = tmp_path / "base.yaml"
    base.write_text(yaml.safe_dump({"benchmark": {"framework": "vllm", "model": "/m", "envs": {}}}), encoding="utf-8")

    variant = GridVariant(name="v")
    variant.runtime_override = runtime.to_runtime_override()

    env_before = dict(os.environ)
    out_yaml = build_variant_yaml(GridRecipe(base_yaml_path=base), variant, output_subdir=tmp_path / "out")
    assert dict(os.environ) == env_before  # os.environ untouched

    materialized = yaml.safe_load(out_yaml.read_text(encoding="utf-8"))
    envs = materialized["benchmark"]["envs"]
    # the server binary resolves the attempt runtime, proven via YAML.
    assert f"{venv}/bin" in envs["PATH"]
    assert envs["HYPERLOOM_FRAMEWORK_PYTHON"] == f"{venv}/bin/python"


def test_opt_venv_path_never_replaced(tmp_path):
    """The attempt bin is PREPENDED; the existing /opt/venv PATH survives."""
    venv = str(tmp_path / "attempt" / "venv")
    envs = {"PATH": "/opt/venv/bin:/usr/bin"}
    apply_runtime_override(envs, FrameworkRuntime(bin_path=f"{venv}/bin", venv_root=venv).to_runtime_override())
    parts = envs["PATH"].split(":")
    assert parts[0] == f"{venv}/bin"  # attempt bin first
    assert "/opt/venv/bin" in parts  # shared venv still present, not replaced
