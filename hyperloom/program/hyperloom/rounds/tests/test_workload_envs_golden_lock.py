# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Behavior-lock tests for ``materialize_config_with_envs``: golden snapshots of the real materialized YAML, plus unset/extra_envs restore."""

from __future__ import annotations

import json

import yaml

from hyperloom.rounds.workload import workload_envs as we
from hyperloom.launch.frozen_base import ServerBase

# Env names that leak process state into the materialized YAML.
_LEAKY_ENV = (
    "TP",
    "EP",
    "ISL",
    "OSL",
    "CONC",
    "MAX_MODEL_LEN",
    "PRECISION",
    "RANDOM_RANGE_RATIO",
    "ROCR_VISIBLE_DEVICES",
    "HSA_VISIBLE_DEVICES",
    "HIP_VISIBLE_DEVICES",
    "CUDA_VISIBLE_DEVICES",
    "GPU_DEVICE_ORDINAL",
    "RUN_EVAL",
    "PROFILE",
    "MODEL_PATH",
    "INFERENCEX_PATH",
    "PORT",
    "HYPERLOOM_PROFILE_MAX_STEPS_CAP",
    "HYPERLOOM_QUALITY_REF",
    "HYPERLOOM_QUALITY_REF_WRITE",
)


def _isolate(monkeypatch):
    for k in _LEAKY_ENV:
        monkeypatch.delenv(k, raising=False)
    # Pin what would otherwise depend on the host (GPU count and the reference recipe in the host's session state),
    # keeping the golden output byte-stable.
    monkeypatch.setattr(we, "session_server_base", ServerBase)


def _write(path, bench):
    path.write_text(yaml.safe_dump({"benchmark": bench}), encoding="utf-8")
    return path


# ── golden YAML snapshots ───────────────────────────────────────────────────

_GOLDEN_SGLANG_BASELINE = """\
benchmark:
  envs:
    TP: 1
    ROCR_VISIBLE_DEVICES: '0'
    HYPERLOOM_ROCR_AUTOFILL: '0'
    NUM_PROMPTS: 320
    NUM_WARMUPS: 8
    EXTRA_SGLANG_ARGS: --variant 4 --watchdog-timeout 1800
    AITER_LOG_TUNED_CONFIG: '1'
    BENCH_TRUST_REMOTE_CODE: '1'
    HF_HUB_TRUST_REMOTE_CODE: '1'
    RUN_EVAL: 'true'
  framework: sglang
  model: /models/foo
"""

_GOLDEN_VLLM = """\
benchmark:
  envs:
    TP: 1
    ROCR_VISIBLE_DEVICES: '0'
    HYPERLOOM_ROCR_AUTOFILL: '0'
    NUM_PROMPTS: 320
    NUM_WARMUPS: 8
    EXTRA_VLLM_ARGS: --max-num-seqs 256
    AITER_LOG_TUNED_CONFIG: '1'
    BENCH_TRUST_REMOTE_CODE: '1'
    HF_HUB_TRUST_REMOTE_CODE: '1'
    RUN_EVAL: 'true'
  framework: vllm
  model: /models/bar
"""

_GOLDEN_PROFILE = """\
benchmark:
  envs:
    PROFILE: '1'
    CONC: 64
    ISL: 1024
    OSL: 1024
    TP: 1
    ROCR_VISIBLE_DEVICES: '0'
    HYPERLOOM_ROCR_AUTOFILL: '0'
    PROFILE_EXTRA_BODY: '{"start_step": 6080, "num_steps": 128, "detailed_annotations":
      true}'
    NUM_PROMPTS: 776
    NUM_WARMUPS: 8
    AITER_LOG_TUNED_CONFIG: '1'
    EXTRA_SGLANG_ARGS: --watchdog-timeout 1800
    BENCH_TRUST_REMOTE_CODE: '1'
    HF_HUB_TRUST_REMOTE_CODE: '1'
    RUN_EVAL: 'true'
  framework: sglang
  model: /models/foo
"""


def test_golden_sglang_baseline(monkeypatch, tmp_path):
    _isolate(monkeypatch)
    src = _write(tmp_path / "sglang.yaml", {"framework": "sglang", "model": "/models/foo", "envs": {}})
    res = we.materialize_config_with_envs(
        src,
        tmp_path / "out",
        launch=we.LaunchLayer(extra_server_args="--variant 4", args_mode="append"),
        options=we.MaterializeOptions(shape=we.WorkloadShape()),
    )
    assert res.read_text(encoding="utf-8") == _GOLDEN_SGLANG_BASELINE


def test_golden_vllm(monkeypatch, tmp_path):
    _isolate(monkeypatch)
    src = _write(tmp_path / "vllm.yaml", {"framework": "vllm", "model": "/models/bar", "envs": {}})
    res = we.materialize_config_with_envs(
        src,
        tmp_path / "out",
        launch=we.LaunchLayer(extra_server_args="--max-num-seqs 256"),
        options=we.MaterializeOptions(shape=we.WorkloadShape()),
    )
    assert res.read_text(encoding="utf-8") == _GOLDEN_VLLM


def test_golden_profile_mode(monkeypatch, tmp_path):
    _isolate(monkeypatch)
    # PROFILE is read from benchmark.envs (YAML), not the process env.
    src = _write(tmp_path / "profile.yaml", {"framework": "sglang", "model": "/models/foo", "envs": {"PROFILE": "1"}})
    res = we.materialize_config_with_envs(
        src, tmp_path / "out", options=we.MaterializeOptions(shape=we.WorkloadShape(conc=64, isl=1024, osl=1024))
    )
    assert res.read_text(encoding="utf-8") == _GOLDEN_PROFILE


# ── unset_envs then restore-from-extra_envs semantics ───────────────────────


def test_unset_env_wins_over_extra_envs_for_the_same_key(monkeypatch, tmp_path):
    _isolate(monkeypatch)
    # KEEP exists in the YAML base, is overridden by extra_envs, then named in unset_envs. The final restore loop
    # re-injects the extra_envs value.
    src = _write(tmp_path / "cfg.yaml", {"framework": "sglang", "model": "/m", "envs": {"KEEP": "base"}})
    res = we.materialize_config_with_envs(
        src,
        tmp_path / "out",
        launch=we.LaunchLayer(extra_envs={"KEEP": "from_extra"}, unset_envs="KEEP"),
        options=we.MaterializeOptions(shape=we.WorkloadShape()),
    )
    envs = yaml.safe_load(res.read_text())["benchmark"]["envs"]
    assert "KEEP" not in envs


def test_unset_env_dropped_when_not_in_extra_envs(monkeypatch, tmp_path):
    _isolate(monkeypatch)
    # KEEP is only in the YAML base and named in unset_envs with no extra_envs entry, so it is popped and never
    # restored.
    src = _write(tmp_path / "cfg.yaml", {"framework": "sglang", "model": "/m", "envs": {"KEEP": "base"}})
    res = we.materialize_config_with_envs(
        src,
        tmp_path / "out",
        launch=we.LaunchLayer(unset_envs="KEEP"),
        options=we.MaterializeOptions(shape=we.WorkloadShape()),
    )
    envs = yaml.safe_load(res.read_text())["benchmark"]["envs"]
    assert "KEEP" not in envs


# ── FLYDSL_EXTRA_SOURCE_DIRS is asked for, and never clobbers a set value ────


def _flydsl_env(monkeypatch, tmp_path, **kwargs):
    """Materialize with a real FlyDSL root on disk; return the rendered envs."""
    _isolate(monkeypatch)
    root = tmp_path / "flydsl"
    root.mkdir(parents=True)
    monkeypatch.setenv("FLYDSL_ROOT", str(root))
    monkeypatch.delenv("FLYDSL_EXTRA_SOURCE_DIRS", raising=False)
    src = _write(
        tmp_path / "cfg.yaml",
        {"framework": "vllm", "model": "/m", "envs": dict(kwargs.pop("yaml_envs", {}))},
    )
    kwargs.setdefault("options", we.MaterializeOptions(shape=we.WorkloadShape()))
    res = we.materialize_config_with_envs(src, tmp_path / "out", **kwargs)
    return yaml.safe_load(res.read_text())["benchmark"]["envs"], str(root)


def test_an_ordinary_benchmark_is_not_given_the_flydsl_source_dirs(monkeypatch, tmp_path):
    # Widening FlyDSL's JIT cache key recompiles kernels, so a baseline, explore or sweep run that patched nothing
    # must not pay for it.
    envs, _root = _flydsl_env(monkeypatch, tmp_path)

    assert "FLYDSL_EXTRA_SOURCE_DIRS" not in envs


def test_the_run_that_applied_a_flydsl_patch_asks_for_the_source_dirs(monkeypatch, tmp_path):
    envs, root = _flydsl_env(
        monkeypatch, tmp_path, options=we.MaterializeOptions(shape=we.WorkloadShape(), flydsl_source_dirs=True)
    )

    # A host with its own FlyDSL install contributes further roots, so the configured one being named is what matters,
    # not the whole list.
    assert root in envs["FLYDSL_EXTRA_SOURCE_DIRS"].split(":")


def test_an_explicitly_configured_value_is_never_clobbered(monkeypatch, tmp_path):
    # The injection used to be the last writer of all, so it overwrote both the YAML base and an extra_envs value the
    # caller had threaded in on purpose.
    from_yaml, _root = _flydsl_env(
        monkeypatch,
        tmp_path,
        yaml_envs={"FLYDSL_EXTRA_SOURCE_DIRS": "/operator/yaml"},
        options=we.MaterializeOptions(shape=we.WorkloadShape(), flydsl_source_dirs=True),
    )
    assert from_yaml["FLYDSL_EXTRA_SOURCE_DIRS"] == "/operator/yaml"

    from_extra, _root2 = _flydsl_env(
        monkeypatch,
        tmp_path / "second",
        launch=we.LaunchLayer(extra_envs={"FLYDSL_EXTRA_SOURCE_DIRS": "/operator/extra"}),
        options=we.MaterializeOptions(shape=we.WorkloadShape(), flydsl_source_dirs=True),
    )
    assert from_extra["FLYDSL_EXTRA_SOURCE_DIRS"] == "/operator/extra"


# ── the frozen base is seeded once, however often a config is re-materialized ──

_LLAMACPP_BASE = "-ngl 99 -fa on -np 1 -c 32768 --jinja -md /models/mtp.gguf --spec-draft-n-max 5"


def _materialize_twice(monkeypatch, tmp_path, framework, base, round_args):
    _isolate(monkeypatch)
    src = _write(tmp_path / "cfg.yaml", {"framework": framework, "model": "/m", "envs": {}})
    options = we.MaterializeOptions(shape=we.WorkloadShape(), server_base=ServerBase(args=base))
    baseline = we.materialize_config_with_envs(src, tmp_path / "baseline", options=options)
    rendered = we.materialize_config_with_envs(
        baseline, tmp_path / "round", launch=we.LaunchLayer(extra_server_args=round_args), options=options
    )
    return yaml.safe_load(rendered.read_text())["benchmark"]["envs"]


def test_a_re_materialized_llamacpp_config_carries_the_base_once(monkeypatch, tmp_path):
    envs = _materialize_twice(monkeypatch, tmp_path, "llamacpp", _LLAMACPP_BASE, "--spec-draft-n-max 3")
    assert envs["EXTRA_LLAMACPP_ARGS"] == f"{_LLAMACPP_BASE} --spec-draft-n-max 3"


def test_a_re_materialized_config_carries_the_session_base_once(monkeypatch, tmp_path):
    _isolate(monkeypatch)
    base = "-tp 1 --trust-remote-code --max-num-seqs 64"
    monkeypatch.setattr(we, "session_server_base", lambda: ServerBase(args=base))
    src = _write(tmp_path / "cfg.yaml", {"framework": "vllm", "model": "/m", "envs": {}})
    baseline = we.materialize_config_with_envs(
        src, tmp_path / "baseline", options=we.MaterializeOptions(shape=we.WorkloadShape())
    )
    rendered = we.materialize_config_with_envs(
        baseline,
        tmp_path / "round",
        launch=we.LaunchLayer(extra_server_args="--enable-prefix-caching"),
        options=we.MaterializeOptions(shape=we.WorkloadShape()),
    )
    envs = yaml.safe_load(rendered.read_text())["benchmark"]["envs"]
    assert envs["EXTRA_VLLM_ARGS"] == f"{base} --enable-prefix-caching"


def _custom_tokenizer_model(tmp_path):
    """A model directory whose ``config.json`` maps a custom AutoTokenizer: an HF loader would need
    ``--trust-remote-code`` for it."""
    model = tmp_path / "model"
    model.mkdir()
    auto_map = {"AutoTokenizer": ["tokenization_custom.CustomTokenizer", None]}
    (model / "config.json").write_text(json.dumps({"model_type": "custom", "auto_map": auto_map}), encoding="utf-8")
    return str(model)


def test_a_llamacpp_config_gets_no_flag_of_an_hf_loader(monkeypatch, tmp_path):
    """llama-server lists neither ``--trust-remote-code`` nor ``--attention-backend`` in its ``--help``, so a launch
    carrying one is refused as ``flag_unknown``."""
    _isolate(monkeypatch)
    model = _custom_tokenizer_model(tmp_path)
    src = _write(tmp_path / "cfg.yaml", {"framework": "llamacpp", "model": model, "envs": {}})
    rendered = we.materialize_config_with_envs(
        src,
        tmp_path / "out",
        target=we.BenchmarkTarget(model_path=model),
        options=we.MaterializeOptions(shape=we.WorkloadShape(), server_base=ServerBase(args=_LLAMACPP_BASE)),
    )
    assert yaml.safe_load(rendered.read_text())["benchmark"]["envs"]["EXTRA_LLAMACPP_ARGS"] == _LLAMACPP_BASE


_LOOM_BASE = "--device amdgpu://?completion_spin_ns=4294967295 --connections 256"


def test_a_loom_config_gets_no_flag_of_an_hf_loader(monkeypatch, tmp_path):
    """loom-serve reads a Loom package's model card, not a checkpoint, and lists neither ``--trust-remote-code`` nor
    ``--attention-backend``, so a baseline launch carrying one stops the session as ``server_argv_invalid``."""
    _isolate(monkeypatch)
    model = _custom_tokenizer_model(tmp_path)
    src = _write(tmp_path / "cfg.yaml", {"framework": "loom", "model": model, "envs": {}})
    rendered = we.materialize_config_with_envs(
        src,
        tmp_path / "out",
        target=we.BenchmarkTarget(model_path=model),
        options=we.MaterializeOptions(shape=we.WorkloadShape(), server_base=ServerBase(args=_LOOM_BASE)),
    )
    assert yaml.safe_load(rendered.read_text())["benchmark"]["envs"]["EXTRA_LOOM_ARGS"] == _LOOM_BASE
