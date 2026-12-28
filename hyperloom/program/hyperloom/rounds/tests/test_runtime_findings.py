# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

from __future__ import annotations

from pathlib import Path

from hyperloom.rounds.runtime_findings import persist_runtime_findings, scan_server_log


def _write(tmp_path: Path, text: str, name: str = "server.log") -> str:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return str(path)


def _detected(report: dict) -> list[tuple[str, str, int]]:
    return [(f["rule_id"], f["subject"], f["count"]) for f in report["findings"] if f["status"] == "detected"]


def _statuses(report: dict) -> dict[str, str]:
    return {f["rule_id"]: f["status"] for f in report["findings"] if f["status"] != "detected"}


VLLM_LOG = (
    "(APIServer pid=11) WARNING 10-09 12:00:00 [interface.py:1461] "
    "Unknown vLLM environment variable detected: VLLM_MOE_N_SPLIT_SCHEDULE\n"
    "(EngineCore_DP0 pid=12) WARNING 10-09 12:00:01 [compilation.py:1183] fuse_rope_kvcache is enabled, "
    "but splitting_ops is None and Inductor graph partition is not enabled.Disabling fuse_rope_kvcache."
    "Please either set splitting_ops to an empty list []or set use_inductor_graph_partition to True "
    "to enable RoPE+KV cache fusion.\n"
    "(EngineCore_DP1 pid=13) WARNING 10-09 12:00:01 [compilation.py:1183] fuse_rope_kvcache is enabled, "
    "but splitting_ops is None and Inductor graph partition is not enabled.Disabling fuse_rope_kvcache.\n"
    "[aiter] shape is M:64, N:7168, K:2048, not found tuned config in /tmp/bf16_tuned_gemm.csv, will use default\n"
    "[aiter] shape is M:128, N:7168, K:2048, not found tuned config in /tmp/bf16_tuned_gemm.csv, will use default\n"
    "[aiter] shape is M:64, N:7168, K:2048, not found tuned config in /tmp/bf16_tuned_gemm.csv, will use default\n"
)


def test_vllm_log_reports_each_rule_once_per_subject(tmp_path):
    report = scan_server_log(_write(tmp_path, VLLM_LOG), "vllm", declared_env=("VLLM_MOE_N_SPLIT_SCHEDULE",))

    assert _detected(report) == [
        ("aiter.tuned_miss", "aiter_tuned_config", 2),
        ("feature_disabled", "fuse_rope_kvcache", 2),
        ("vllm.unknown_env", "VLLM_MOE_N_SPLIT_SCHEDULE", 1),
    ]
    assert _statuses(report) == {
        "capability_disabled": "not_detected",
        "engine_adjusted": "not_detected",
        "runtime.traceback": "not_detected",
    }


def test_an_aiter_miss_counts_each_shape_it_names_and_a_hit_counts_none(tmp_path):
    log = (
        "[aiter] shape is M:512, N:5120, K:17408, q_dtype_w:torch.float8_e4m3fn, "
        "not found tuned config in /x/candidate.csv, will use default config!\n"
        "(Worker_TP7 pid=380239) [aiter] shape is M:16384, N:4608, K:8192 dtype='torch.bfloat16' "
        "found padded_M: 8192, N:4608, K:8192 is tuned on cu_num = 256 in /x/merged_tuned_dense_bf16.csv,\n"
        "[aiter] shape is M:8192, N:7168, K:5120, not found tuned config in /x/candidate.csv, will use default!\n"
    )

    assert _detected(scan_server_log(_write(tmp_path, log), "vllm")) == [("aiter.tuned_miss", "aiter_tuned_config", 2)]


def test_unknown_env_reports_only_declared_names(tmp_path):
    log = "".join(
        f"(APIServer pid=11) WARNING 09-22 14:58:51 [envs.py:1734] Unknown vLLM environment variable detected: {name}\n"
        for name in ("VLLM_PYTHON", "VLLM_VENV_ROOT", "VLLM_ATTENTION_BACKEND")
    )
    report = scan_server_log(_write(tmp_path, log), "vllm", declared_env={"VLLM_ATTENTION_BACKEND", "TP"})

    assert _detected(report) == [("vllm.unknown_env", "VLLM_ATTENTION_BACKEND", 1)]


def test_unknown_env_without_declared_names_is_not_detected(tmp_path):
    log = "Unknown vLLM environment variable detected: VLLM_PYTHON\n"
    report = scan_server_log(_write(tmp_path, log), "vllm")

    assert _detected(report) == []
    assert _statuses(report)["vllm.unknown_env"] == "not_detected"


def test_traceback_subject_is_exception_class_behind_process_prefix(tmp_path):
    log = (
        "(EngineCore_DP0 pid=12) ERROR 10-09 12:00:05 [core.py:900] EngineCore encountered an issue.\n"
        "(EngineCore_DP0 pid=12) Traceback (most recent call last):\n"
        '(EngineCore_DP0 pid=12)   File "/opt/vllm/v1/engine/core.py", line 890, in run\n'
        "(EngineCore_DP0 pid=12)     raise RuntimeError(msg)\n"
        "(EngineCore_DP0 pid=12) RuntimeError: HIP error: invalid device function\n"
    )
    report = scan_server_log(_write(tmp_path, log), "vllm")

    assert _detected(report) == [("runtime.traceback", "RuntimeError", 1)]
    traceback = next(f for f in report["findings"] if f["rule_id"] == "runtime.traceback")
    assert traceback["category"] == "correctness"
    assert traceback["evidence"] == "RuntimeError: HIP error: invalid device function"


def test_traceback_subject_behind_vllm_logger_prefix(tmp_path):
    prefix = "(APIServer pid=29434) ERROR 09-22 15:43:00 [async_llm.py:819]"
    log = (
        f"{prefix} AsyncLLM output_handler failed.\n"
        f"{prefix} Traceback (most recent call last):\n"
        f'{prefix}   File "/opt/hyperloom/vllm/vllm/v1/engine/core_client.py", line 1105, in get_output_async\n'
        f"{prefix}     raise self._format_exception(outputs) from None\n"
        f"{prefix} vllm.v1.engine.exceptions.EngineDeadError: EngineCore encountered an issue.\n"
        "(APIServer pid=29434) INFO:     Shutting down\n"
    )
    report = scan_server_log(_write(tmp_path, log), "vllm")

    assert _detected(report) == [("runtime.traceback", "vllm.v1.engine.exceptions.EngineDeadError", 1)]
    traceback = next(f for f in report["findings"] if f["rule_id"] == "runtime.traceback")
    assert traceback["evidence"] == "vllm.v1.engine.exceptions.EngineDeadError: EngineCore encountered an issue."


def test_traceback_subject_behind_torch_rank_prefix(tmp_path):
    prefix = "[rank0]:W0914 19:04:11.578000 74827 torch/_inductor/codecache.py:639] [0/0]"
    log = (
        f"{prefix} Failed to pickle cache key\n"
        f"{prefix} Traceback (most recent call last):\n"
        f'{prefix}   File "/opt/venv/lib/python3.12/site-packages/torch/_inductor/codecache.py", line 629, in dumps\n'
        f"{prefix}     self.dump(obj)\n"
        f"{prefix} RuntimeError: <pybind11 object> is not pickleable\n"
    )
    report = scan_server_log(_write(tmp_path, log), "sglang")

    assert _detected(report) == [("runtime.traceback", "RuntimeError", 1)]


def test_shutdown_tracebacks_are_not_findings(tmp_path):
    log = (
        "[2026-09-14 15:48:56] ERROR:    Exception in ASGI application\n"
        "Traceback (most recent call last):\n"
        '  File "/usr/lib/python3.12/asyncio/runners.py", line 194, in run\n'
        "    return runner.run(main)\n"
        "SystemExit: 0\n"
        "\n"
        "During handling of the above exception, another exception occurred:\n"
        "\n"
        "Traceback (most recent call last):\n"
        '  File "/usr/lib/python3.12/asyncio/tasks.py", line 520, in wait_for\n'
        "    return await fut\n"
        "asyncio.exceptions.CancelledError\n"
        "[2026-09-14 15:48:56] ERROR:    Exception in ASGI application\n"
    )
    report = scan_server_log(_write(tmp_path, log), "sglang")

    assert _detected(report) == []
    assert _statuses(report)["runtime.traceback"] == "not_detected"


def test_traceback_without_exception_line_keeps_empty_subject(tmp_path):
    log = (
        "Traceback (most recent call last):\n"
        '  File "/sgl-workspace/sglang/python/sglang/srt/managers/scheduler.py", line 10, in run\n'
        "[2026-09-14 15:48:56] Scheduler exited unexpectedly\n"
    )
    report = scan_server_log(_write(tmp_path, log), "sglang")

    assert _detected(report) == [("runtime.traceback", "", 1)]


def test_sglang_capability_and_adjusted_settings(tmp_path):
    log = (
        "[2026-10-09 12:00:00] chunked prefill size is adjusted from 16384 to 8192\n"
        "[2026-10-09 12:00:01] aiter_mla_supported() returned False\n"
    )
    report = scan_server_log(_write(tmp_path, log), "sglang")

    assert _detected(report) == [
        ("capability_disabled", "aiter_mla_supported", 1),
        ("engine_adjusted", "chunked_prefill_size", 1),
    ]
    assert "vllm.unknown_env" not in _statuses(report)


SGLANG_GATED_LOG = (
    "[2026-11-02 21:05:22] HIP shared experts fusion is validated only for TP4 and TP8. "
    "Shared experts fusion optimization is disabled.\n"
    "[2026-11-02 21:05:48] Config does not support fused shared expert(s). "
    "Shared experts fusion optimization is disabled.\n"
    "[2026-11-02 21:05:56] DSA KPool metadata fusion unsupported for this platform/geometry; "
    "retaining ordinary metadata\n"
    "[2026-11-02 21:05:57 TP0] Overlap scheduler is disabled because of using eagle speculative decoding.\n"
)


def test_sglang_gate_messages_name_the_gate_not_the_shared_disable_line_or_a_forced_disable(tmp_path):
    report = scan_server_log(_write(tmp_path, SGLANG_GATED_LOG), "sglang")

    assert _detected(report) == [
        ("feature_disabled", "DSA KPool metadata fusion", 1),
        ("feature_disabled", "HIP shared experts fusion", 1),
        ("feature_disabled", "Shared experts fusion", 1),
    ]


def test_clearing_the_gate_resolves_it_while_another_path_stays_disabled(tmp_path):
    before = scan_server_log(_write(tmp_path, SGLANG_GATED_LOG), "sglang")
    fused = SGLANG_GATED_LOG.replace(
        "HIP shared experts fusion is validated only for TP4 and TP8. Shared experts fusion optimization is disabled.",
        "Shared experts fusion optimization enabled.",
    )
    after = scan_server_log(_write(tmp_path, fused, "after.log"), "sglang")

    assert ("feature_disabled", "HIP shared experts fusion", 1) in _detected(before)
    assert [(rule, subject) for rule, subject, _ in _detected(after) if rule == "feature_disabled"] == [
        ("feature_disabled", "DSA KPool metadata fusion"),
        ("feature_disabled", "Shared experts fusion"),
    ]


def test_disabled_patterns_ignore_lowercase_and_plural_mentions(tmp_path):
    log = (
        "torchcodec is unavailable; video audio-track detection and audio decoding are disabled\n"
        "[2026-11-02 21:05:22] the prefix cache is disabled\n"
    )
    report = scan_server_log(_write(tmp_path, log), "sglang")

    assert _statuses(report)["feature_disabled"] == "not_detected"


def test_a_bare_disabled_line_counts_only_for_a_fusion_or_an_optimization(tmp_path):
    log = (
        "Request logging is disabled\n"
        "Telemetry is disabled\n"
        "[2026-11-02 21:05:22] Response store is disabled. Stateful Responses require a store.\n"
        "[2026-11-02 21:05:22] Cuda graph is disabled because deepep_mode=`normal`\n"
        "[2026-11-02 21:05:22] Diffusion is disabled for this model\n"
        "(APIServer pid=11) INFO 10-09 12:00:01 [api_server.py:210] Metrics export has been disabled\n"
        "(APIServer pid=11) WARNING 10-09 12:00:01 [sleep.py:40] Sleep mode is not supported on this platform.\n"
        "Colored output is not supported on this terminal\n"
        "[2026-11-02 21:05:23] Graph optimization has been disabled\n"
        "(EngineCore_DP0 pid=12) WARNING 10-09 12:00:02 [fusion.py:88] Allreduce fusion is not supported on this GPU\n"
    )
    report = scan_server_log(_write(tmp_path, log), "sglang")

    assert _detected(report) == [("feature_disabled", "Allreduce fusion", 1), ("feature_disabled", "Graph", 1)]


def test_a_lowercase_mention_earlier_on_the_line_does_not_hide_the_gate(tmp_path):
    log = "[2026-11-02 21:05:22] fallback is supported only for TP1. HIP fusion is validated only for TP4 and TP8.\n"
    report = scan_server_log(_write(tmp_path, log), "sglang")

    assert _detected(report) == [("feature_disabled", "HIP fusion", 1)]


def test_a_feature_name_longer_than_eighty_characters_is_not_read(tmp_path):
    name = "A" + "b" * 79
    log = f"{name} optimization is disabled\n{name}b optimization is disabled\n"
    report = scan_server_log(_write(tmp_path, log), "sglang")

    assert _detected(report) == [("feature_disabled", name, 1)]


SGLANG_COMM_LOG = (
    "[2026-09-10 14:31:35 TP3] [AR] All-reduce call path: NCCL (custom AR disabled)\n"
    "[2026-09-10 14:31:35 TP4] [AR] All-reduce call path: NCCL (custom AR disabled)\n"
    "[2026-09-11 05:05:26 TP4] multimem all-gather disabled "
    "(module 'torch.distributed._symmetric_memory' has no attribute 'set_signal_pad_size')\n"
)


def test_sglang_reports_communication_fallbacks(tmp_path):
    report = scan_server_log(_write(tmp_path, SGLANG_COMM_LOG), "sglang")

    assert _detected(report) == [
        ("comm.custom_ar_disabled", "custom_all_reduce", 2),
        ("comm.multimem_allgather_disabled", "multimem_all_gather", 1),
    ]
    finding = next(f for f in report["findings"] if f["rule_id"] == "comm.multimem_allgather_disabled")
    assert finding["category"] == "perf_path"
    assert finding["evidence"] == (
        "[2026-09-11 05:05:26 TP4] multimem all-gather disabled "
        "(module 'torch.distributed._symmetric_memory' has no attribute 'set_signal_pad_size')"
    )


def test_communication_fallback_rules_are_sglang_only(tmp_path):
    report = scan_server_log(_write(tmp_path, SGLANG_COMM_LOG), "vllm")

    assert _detected(report) == []
    assert not {f["rule_id"] for f in report["findings"]} & {
        "comm.custom_ar_disabled",
        "comm.multimem_allgather_disabled",
    }


def test_atom_skips_rules_it_cannot_observe(tmp_path):
    report = scan_server_log(_write(tmp_path, "server ready\n"), "atom")

    assert _statuses(report) == {
        "feature_disabled": "not_detected",
        "capability_disabled": "not_detected",
        "aiter.tuned_miss": "not_detected",
        "runtime.traceback": "not_detected",
    }


def test_missing_log_marks_every_rule_unknown(tmp_path):
    report = scan_server_log(None, "custom")

    assert [(f["rule_id"], f["status"], f["reason"]) for f in report["findings"]] == [
        ("feature_disabled", "unknown", "no_server_log"),
        ("capability_disabled", "unknown", "no_server_log"),
        ("aiter.tuned_miss", "unknown", "no_server_log"),
        ("runtime.traceback", "unknown", "no_server_log"),
    ]


def test_unreadable_log_marks_every_rule_unknown(tmp_path):
    report = scan_server_log(str(tmp_path / "absent.log"), "vllm")

    assert {f["reason"] for f in report["findings"]} == {"unreadable: FileNotFoundError"}
    assert {f["status"] for f in report["findings"]} == {"unknown"}


def test_evidence_is_flattened_and_defanged(tmp_path):
    log = "WARNING Disabling cascade attention <script>```\n"
    report = scan_server_log(_write(tmp_path, log), "sglang")

    finding = next(f for f in report["findings"] if f["rule_id"] == "feature_disabled")
    assert finding["subject"] == "cascade attention \u2039script\u203a`\u200b``"
    assert finding["evidence"] == "WARNING Disabling cascade attention \u2039script\u203a`\u200b``"


def test_persist_writes_slot_file(tmp_path):
    report = scan_server_log(None, "custom")
    persist_runtime_findings(report, slot=tmp_path / "variant_00_x")

    assert (tmp_path / "variant_00_x" / "runtime_findings.json").read_text(encoding="utf-8").startswith("{")


_SLOT = "9.01.100.000 I slot print_timing: id  0 | task 12 |"
LLAMA_SERVER_LOG = (
    f"{_SLOT} prompt eval time =     562.90 ms /   220 tokens (    2.56 ms per token,   390.83 tokens per second)\n"
    f"{_SLOT}        eval time =   12621.18 ms /   512 tokens (   24.70 ms per token,    40.49 tokens per second)\n"
    f"{_SLOT}       total time =   13184.08 ms /   732 tokens\n"
    f"{_SLOT} draft acceptance = 0.47872 (  360 accepted /   752 generated), mean len =  3.38\n"
)
_TIMING_LINES = [
    (
        "9.01.100.000 I slot print_timing: id 0 | task 12 | eval time = 12621.18 ms / 512 tokens ( 24.70 ms per token, "
        "40.49 tokens per second)"
    ),
    (
        "9.01.100.000 I slot print_timing: id 0 | task 12 | draft acceptance = 0.47872 ( 360 accepted / 752 generated), "
        "mean len = 3.38"
    ),
]


def test_the_report_of_a_checkout_built_server_keeps_the_last_timing_lines_of_its_log(tmp_path):
    log = _write(tmp_path, LLAMA_SERVER_LOG)

    report = scan_server_log(log, "llamacpp")

    assert (report["schema_version"], report["timing_lines"]) == (1, _TIMING_LINES)
    assert "timing_lines" not in scan_server_log(None, "llamacpp")
    assert "timing_lines" not in scan_server_log(str(tmp_path / "absent.log"), "llamacpp")


def test_the_report_of_any_other_server_has_the_keys_and_the_version_it_had(tmp_path):
    log = _write(tmp_path, LLAMA_SERVER_LOG)

    for framework in ("sglang", "vllm", "custom"):
        for path in (log, None, str(tmp_path / "absent.log")):
            report = scan_server_log(path, framework)
            assert sorted(report) == ["findings", "framework", "log_path", "schema_version"]
            assert report["schema_version"] == 1
