# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""``baseline_failed`` root-cause surfacing tests."""

from __future__ import annotations


from hyperloom.rounds.failure_evidence import classify_root_cause_type

_BENIGN_WARN = (
    "[WARN] Error: [Errno 2] No such file or directory: '/app/.../transformers/models/cohere2/modeling_cohere2.py'"
)

_SERVER_LOG_OOM = (
    "non-default args: {'tensor_parallel_size': 8}\n"
    "[aiter] import [module_aiter_core] ...\n"
    "[2] [FATAL ERROR]: HIP failure: 'out of memory' "
    "(in ncclCommInitRank during init_model_parallel)\n"
    "RuntimeError: NCCL error: unhandled cuda error\n"
    "EngineCore failed to start.\n"
)

# A subprocess_nonzero stderr tail that mixes the benign WARN with the real fault on separate lines.
_MIXED_STDERR = (
    f"{_BENIGN_WARN}\n"
    "Loading safetensors checkpoint shards: 100% complete\n"
    "[2] [FATAL ERROR]: HIP failure: 'out of memory' during ncclCommInitRank\n"
)


def test_classify_root_cause_type():
    assert classify_root_cause_type("server_init_dead", "HIP out of memory") == "oom"
    assert classify_root_cause_type("timeout", "baseline benchmark exceeded 600s") == "benchmark_timeout"
    assert classify_root_cause_type("server_init_dead", "EngineCore failed to start") == "engine_core_init"
    assert classify_root_cause_type("subprocess_nonzero", "boom") == "unknown"
    assert classify_root_cause_type("unknown", "") == "unknown"


def test_classify_root_cause_type_needs_evidence_of_a_death():
    """A nonzero exit Hyperloom could not explain is not a crash on its own."""
    clean_shutdown = (
        "replay finished: 4097/4097 requests served in 4486.0s\n"
        "power validation failed: expected 4 GPUs, sampled 8\n"
        "INFO: server received SIGTERM, worker 3 of 4 shutting down\n"
    )
    assert classify_root_cause_type("subprocess_nonzero", clean_shutdown) == "unknown"
    assert (
        classify_root_cause_type("subprocess_nonzero", "RuntimeError: NCCL error: unhandled system error")
        == "worker_crash"
    )
    assert classify_root_cause_type("subprocess_nonzero", "rank 3 killed by signal 11 (core dumped)") == "worker_crash"


def test_classify_root_cause_type_benign_nccl_warn_is_not_a_crash():
    """NCCL prints WARN lines on healthy launches, so a warning is not evidence of a death."""
    warn = (
        "ip-10-0-0-4:142:367 [0] NCCL WARN Missing ncclnet symbol, using internal network plugin\n"
        "replay finished: 4097/4097 requests served in 4486.0s\n"
    )
    assert classify_root_cause_type("subprocess_nonzero", warn) == "unknown"


def test_classify_root_cause_type_hardware_deaths():
    """The ways a worker dies on this hardware each count as evidence of a death."""
    assert (
        classify_root_cause_type(
            "subprocess_nonzero",
            "Memory access fault by GPU node-2 on address 0x7f1c00000000. Reason: Page not present",
        )
        == "worker_crash"
    )
    assert classify_root_cause_type("subprocess_nonzero", "Fatal Python error: Aborted") == "worker_crash"
    assert (
        classify_root_cause_type("subprocess_nonzero", "CUDA error: an illegal memory access was encountered")
        == "worker_crash"
    )
    assert (
        classify_root_cause_type(
            "subprocess_nonzero", "terminate called after throwing an instance of 'c10::DistBackendError'"
        )
        == "worker_crash"
    )
    # A negative exit status is a signal, however the launcher spaces it out.
    assert classify_root_cause_type("subprocess_nonzero", "  exitcode  : -6 (pid: 118231)") == "worker_crash"
    assert classify_root_cause_type("subprocess_nonzero", "exitcode: -11") == "worker_crash"


def test_classify_root_cause_type_death_outranks_the_harness_class():
    """A crash after the last request is a crash, not the harness refusing the measurement."""
    assert (
        classify_root_cause_type(
            "round_nonzero_invalid_measurement", "Memory access fault by GPU node-2 on address 0x7f1c00000000"
        )
        == "worker_crash"
    )


def test_classify_root_cause_type_harness_class():
    """A class the attribution table calls harness-side is reported as such."""
    assert (
        classify_root_cause_type("round_nonzero_invalid_measurement", "benchmark exited 3 after the last request")
        == "benchmark_harness"
    )


def test_classify_root_cause_type_engine_capacity():
    cause = "ValueError: max_num_seqs (256) exceeds available Mamba cache blocks (237)."
    assert classify_root_cause_type("engine_capacity", cause) == "engine_capacity"
    # The class is recovered from the text when only a generic class was recorded.
    assert classify_root_cause_type("server_init_dead", f"EngineCore failed to start\n{cause}") == "engine_capacity"


def test_classify_root_cause_type_kv_cache_oom():
    assert (
        classify_root_cause_type(
            "kv_cache_oom",
            "Loaded weights leave no GPU memory for the KV cache",
        )
        == "kv_cache_oom"
    )
    assert (
        classify_root_cause_type(
            "subprocess_nonzero",
            "Raise --mem-fraction-static above 0.737",
        )
        == "kv_cache_oom"
    )


def test_classify_root_cause_ignores_mem_fraction_static_in_argv():
    # A generic failure whose text merely echoes --mem-fraction-static in the launch command must not be mislabeled
    # kv_cache_oom.
    result = classify_root_cause_type(
        "subprocess_nonzero",
        "server cmd: python -m sglang.launch_server --mem-fraction-static 0.9 --tp 8; exited 1 with a segfault",
    )
    assert result != "kv_cache_oom"


def test_classify_root_cause_kv_cache_oom_specific_phrase_still_matches():
    # The "Raise --mem-fraction-static above" remediation line is a genuine KV-cache OOM signal even when error_class
    # is generic.
    assert (
        classify_root_cause_type(
            "subprocess_nonzero",
            "ValueError: ... Raise --mem-fraction-static above 0.737",
        )
        == "kv_cache_oom"
    )
