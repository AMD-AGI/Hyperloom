# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The launch evidence a round records, read from its server log."""

from __future__ import annotations

from pathlib import Path


from hyperloom.common.launch_log_evidence import (
    operand_digest,
)


#: vLLM 0.33 and 0.34 log this at INFO when started without ``--enable-scale-out``.
_VLLM_SCALE_OUT_HINT = (
    "(APIServer pid=157627) INFO 11-18 01:58:50 [factories.py:105] Scale-out endpoints are disabled. "
    "Restart vllm serve with --enable-scale-out to enable them.\n"
)


def test_vllm_advice_leaves_the_launch_to_the_engine_record(tmp_path: Path) -> None:
    from hyperloom.rounds.workload.launch_evidence import (
        RequestedLaunch,
        build_launch_evidence,
    )

    config, slot, log = _vllm_slot(tmp_path, _VLLM_SCALE_OUT_HINT + _VLLM_NON_DEFAULT)
    evidence = build_launch_evidence(
        RequestedLaunch(config, "vllm", model_path="/models/m"),
        actual_server_log=log,
        slot=slot,
    )
    assert evidence["observed_server_launch_flags"] == ""
    assert evidence["observed_server_identity"]["tensor_parallel_size"] == 4
    assert evidence["observed_model_binding"]["model_digest"] == operand_digest("/models/m")
    assert evidence["observed_model_binding"]["tp"] == "4"


_VLLM_NON_DEFAULT = (
    "(APIServer pid=1) INFO 09-14 07:03:07 [utils.py:233] non-default args: "
    "{'model_tag': '/models/m', 'port': 38035, 'model': '/models/m', "
    "'trust_remote_code': True, 'max_model_len': 4096, 'tensor_parallel_size': 4, "
    "'kv_cache_dtype': 'fp8', 'gpu_memory_utilization': 0.95, "
    "'compilation_config': CompilationConfig(level=3, backend='inductor')}\n"
)


def test_the_vllm_binding_carries_the_width_and_digests_the_model(tmp_path: Path) -> None:
    import hashlib

    from hyperloom.common.launch_log_evidence import observed_server_identity_from_log
    from hyperloom.rounds.workload.launch_evidence import _binding_from_vllm_identity

    log = tmp_path / "server.log"
    log.write_text(_VLLM_NON_DEFAULT, encoding="utf-8")
    binding = _binding_from_vllm_identity(observed_server_identity_from_log(str(log), "vllm"))

    assert binding["tp"] == "4"
    assert binding["model_digest"] == "sha256:" + hashlib.sha256(b"/models/m").hexdigest()
    assert "/models/m" not in str(binding), "a host model path must not travel in the binding"


def _vllm_slot(tmp_path, log_text: str):
    """A minimal measured-launch slot with a vLLM server log."""
    slot = tmp_path / "slot"
    slot.mkdir(parents=True, exist_ok=True)
    config = tmp_path / "bench.yaml"
    config.write_text("benchmark: {}\n", encoding="utf-8")
    log = slot / "server.log"
    log.write_text(log_text, encoding="utf-8")
    return config, slot, str(log)


def test_a_vllm_launch_reaches_the_evidence_through_the_production_entry_point(tmp_path):
    """Pins the WIRING, not just the reader.

    The reader and the binding helper were each covered directly, so deleting
    the whole vLLM branch out of ``build_launch_evidence`` left every one of
    those tests passing while no vLLM launch was bound to anything. This goes
    through the production entry point, which is the only thing that fails when
    the branch is removed.
    """
    from hyperloom.rounds.workload.launch_evidence import (
        RequestedLaunch,
        build_launch_evidence,
    )

    config, slot, log = _vllm_slot(
        tmp_path,
        "INFO 09-14 07:00:00 [config.py:1] non-default args: "
        "{'model': '/models/m', 'tensor_parallel_size': 4, 'quantization': 'fp8'}\n",
    )
    evidence = build_launch_evidence(
        RequestedLaunch(config, "vllm", model_path="/models/m"),
        actual_server_log=log,
        slot=slot,
    )
    identity = evidence["observed_server_identity"]
    assert identity["tensor_parallel_size"] == 4
    assert identity["quantization"] == "fp8"
    assert evidence["observed_model_binding"]


def test_a_quoted_marker_is_not_accepted_as_a_vllm_launch_through_the_entry_point(tmp_path):
    """User- or attacker-supplied text echoed into the log quotes the marker
    but carries no launch record; binding to it reports settings the server
    never ran with."""
    from hyperloom.rounds.workload.launch_evidence import (
        RequestedLaunch,
        build_launch_evidence,
    )

    config, slot, log = _vllm_slot(
        tmp_path,
        "WARNING 09-14 07:00:00 [x.py:1] ignored user text: "
        "\"non-default args: {'model': '/wanted', 'tensor_parallel_size': 4}\"\n",
    )
    evidence = build_launch_evidence(
        RequestedLaunch(config, "vllm", model_path="/wanted"),
        actual_server_log=log,
        slot=slot,
    )
    assert not evidence["observed_server_identity"]


def test_a_preceding_dict_does_not_displace_the_real_vllm_record(tmp_path):
    """Extraction anchored at the line's first brace reads an unrelated dict
    and ignores the actual record that follows it on the same line."""
    from hyperloom.rounds.workload.launch_evidence import (
        RequestedLaunch,
        build_launch_evidence,
    )

    config, slot, log = _vllm_slot(
        tmp_path,
        "INFO 09-14 07:00:00 [config.py:1] context={'model': '/wanted', 'tensor_parallel_size': 8} "
        "non-default args: {'model': '/actual', 'tensor_parallel_size': 2}\n",
    )
    evidence = build_launch_evidence(
        RequestedLaunch(config, "vllm", model_path="/actual"),
        actual_server_log=log,
        slot=slot,
    )
    assert evidence["observed_server_identity"]["tensor_parallel_size"] == 2


def test_a_brace_inside_a_vllm_model_path_does_not_truncate_the_record(tmp_path):
    """A ``}`` inside a string is not structure; ending the payload there drops
    every field after it, including the parallelism the decision compares."""
    from hyperloom.rounds.workload.launch_evidence import (
        RequestedLaunch,
        build_launch_evidence,
    )

    config, slot, log = _vllm_slot(
        tmp_path,
        "INFO 09-14 07:00:00 [config.py:1] non-default args: {'model': '/models/m}', 'tensor_parallel_size': 4}\n",
    )
    evidence = build_launch_evidence(
        RequestedLaunch(config, "vllm", model_path="/models/m}"),
        actual_server_log=log,
        slot=slot,
    )
    assert evidence["observed_server_identity"]["tensor_parallel_size"] == 4


def test_a_failing_server_log_reader_propagates_from_the_entry_point(tmp_path, monkeypatch):
    import pytest

    from hyperloom.rounds.workload import launch_evidence as evidence_module

    def _boom(*_args, **_kwargs):
        raise RuntimeError("log reader bug")

    monkeypatch.setattr(evidence_module, "observed_server_config_from_log", _boom)
    config, slot, log = _vllm_slot(tmp_path, "INFO 09-14 07:00:00 [config.py:1] anything\n")

    with pytest.raises(RuntimeError, match="log reader bug"):
        evidence_module.build_launch_evidence(
            evidence_module.RequestedLaunch(config, "vllm"),
            actual_server_log=log,
            slot=slot,
        )
