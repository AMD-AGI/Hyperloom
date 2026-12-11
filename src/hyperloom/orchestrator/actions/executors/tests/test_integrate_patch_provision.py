# SPDX-FileCopyrightText: 2025 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests for the attempt-runtime provision-stage wiring in integrate_patch."""

from __future__ import annotations


import pytest
import yaml

from hyperloom.rounds.grid.grid_runner import GridVariant, build_variant_yaml, GridRecipe
from hyperloom.rounds.runtime_environment import apply_runtime_override
from hyperloom.build_runtime.stack_actions import (
    EnablementStackAction,
    FrameworkRuntime,
    ProvisionResult,
)


def _params(**extra) -> dict:
    """Params for an enablement round."""
    return {"enablement": True, **extra}


_REQUEST = {"packages": ["transformers==4.57.1"], "capability": "deepseek_v4"}


def _candidate(framework: str = "vllm") -> dict:
    return EnablementStackAction(
        framework=framework,
        capability="deepseek_v4",
        acquisition_method="wheel",
        index_url="https://rocm.repo/whl",
        packages=("vllm",),
    ).to_state()


class _FakeAdapter:
    """Adapter double whose provision outcome is programmable."""

    def __init__(self, result: ProvisionResult):
        self._result = result
        self.provision_calls = 0

    def provision(self, action, attempt_dir):
        self.provision_calls += 1
        # Simulate an on-disk venv so GC has something to remove.
        (attempt_dir / "venv" / "bin").mkdir(parents=True, exist_ok=True)
        (attempt_dir / "provision.log").write_text("$ pip install\nrc=1\n", encoding="utf-8")
        return self._result

    def build_stack_action(self, request):
        return EnablementStackAction.from_state(_candidate())


def _ok_result(venv_root: str) -> ProvisionResult:
    return ProvisionResult(
        ok=True,
        runtime=FrameworkRuntime(
            bin_path=f"{venv_root}/bin",
            python_path=f"{venv_root}/bin/python",
            venv_root=venv_root,
        ),
        installed_versions={"vllm": "0.21.0"},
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


def _forbid_the_adapter(monkeypatch) -> None:
    def _forbidden(_fw):
        pytest.fail("adapter must not be consulted for a round that acquires nothing")

    monkeypatch.setattr("hyperloom.build_runtime.adapters.get_adapter", _forbidden)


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
