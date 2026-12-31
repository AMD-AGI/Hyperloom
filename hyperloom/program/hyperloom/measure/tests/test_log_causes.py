# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A failed test's reason names the cause its server log or its benchmark's stderr states.

The logs are shaped like real ones, of three kinds a reason must name instead of ``no_known_signature``: the server
refusing its own command line, the evaluation client answered ``400``, and a worker dying on a Python exception. The
fourth, an import that failed, is what an SGLang server asked for ``--load-format fastsafetensors`` writes to its
server.log. The two HIP logs are the kind that could read as ``hip_kernel_missing`` although no kernel is missing: an
out-of-bounds read and an invalidated CUDA graph capture.
"""

from __future__ import annotations

import pytest

from hyperloom.measure import log_causes
from hyperloom.measure.failures import FailureClass, FailureEvidence, classify_test_failure, decides_test
from hyperloom.measure.tests import eval_refusal_logs

ARGPARSE_LOG = (
    "usage: launch_server.py [-h] --model-path MODEL_PATH [--tokenizer-path TOKENIZER_PATH]\n"
    "                        [--tokenizer-mode {auto,slow}] [--chunked-prefill-size CHUNKED_PREFILL_SIZE]\n"
    "                        [--chunked-prefill-with-prefix-cache] [--tp-size TP_SIZE]\n"
    "launch_server.py: error: ambiguous option: --chunked-prefill could match --chunked-prefill-size, "
    "--chunked-prefill-with-prefix-cache\n"
)

SERVER_LOG_WITH_BAD_REQUEST = (
    "[2000-01-01 00:00:00 TP0] Decode batch. #running-req: 64, #token: 70000, token usage: 0.21, gen throughput (token/s): 1000.0\n"
    'INFO:     127.0.0.1:40000 - "POST /v1/chat/completions HTTP/1.1" 400 Bad Request\n'
    "[2000-01-01 00:00:00 TP0] Decode batch. #running-req: 0, #token: 0, token usage: 0.00, gen throughput (token/s): 0.0\n"
)
LM_EVAL_STDERR = (
    "2000-01-01:00:00:00 INFO     [evaluator:305] Running generate_until requests\n"
    "2000-01-01:00:00:00 WARNING  [models.api_models:489] API request failed with error message: "
    '{"object":"error","message":"This model\'s maximum context length is 5000 tokens. However, you requested 5500 '
    'tokens in the messages.","type":"BadRequestError","param":null,"code":400}. Retrying...\n'
    "Traceback (most recent call last):\n"
    '  File "/opt/venv/lib/python3.12/site-packages/lm_eval/models/api_models.py", line 512, in amodel_call\n'
    "    response.raise_for_status()\n"
    "aiohttp.client_exceptions.ClientResponseError: 400, message='Bad Request', "
    "url='http://127.0.0.1:30000/v1/chat/completions'\n"
)

PYTHON_EXCEPTION_LOG = (
    "[2000-01-01 00:00:00 TP0] Scheduler hit an exception: Traceback (most recent call last):\n"
    '  File "/sgl-workspace/sglang/python/sglang/srt/managers/scheduler.py", line 2531, in run_scheduler_process\n'
    "    scheduler.event_loop_overlap()\n"
    '  File "/sgl-workspace/aiter/aiter/ops/gemm_op_a8w8.py", line 301, in gemm_a8w8_bpreshuffle\n'
    '    assert m % 16 == 0, f"M must be a multiple of 16, got {m}"\n'
    "AssertionError: M must be a multiple of 16, got 63\n"
    "\n"
    "[2000-01-01 00:00:00] Received sigquit from a child process. It usually means the child failed.\n"
)
VLLM_PREFIXED_EXCEPTION_LOG = (
    "(EngineCore_0 pid=100) ERROR 01-01 00:00:00 [core.py:700] Traceback (most recent call last):\n"
    '(EngineCore_0 pid=100) ERROR 01-01 00:00:00 [core.py:700]   File "vllm/v1/engine/core.py", line 691, in run\n'
    "(EngineCore_0 pid=100) ERROR 01-01 00:00:00 [core.py:700] ValueError: 8 attention heads cannot be split into 3 shards\n"
)
FASTSAFETENSORS_LOG = (
    "[2000-01-01 00:00:00] Ignore import error when loading sglang.srt.models.falcon_mamba: cannot import name "
    "'causal_conv1d_fn' from 'sglang.srt.layers.attention.mamba.mamba' "
    "(/sgl-workspace/sglang/python/sglang/srt/layers/attention/mamba/mamba.py)\n"
    "[2000-01-01 00:00:00] Ignore import error when loading sglang.srt.models.inkling: No module named 'cutlass'\n"
    "[2000-01-01 00:00:00] Ignore import error when loading sglang.srt.models.mamba: cannot import name "
    "'causal_conv1d_fn' from 'sglang.srt.layers.attention.mamba.mamba' "
    "(/sgl-workspace/sglang/python/sglang/srt/layers/attention/mamba/mamba.py)\n"
    "[2000-01-01 00:00:00] Scheduler hit an exception: Traceback (most recent call last):\n"
    "    raise ImportError(\n"
    "ImportError: Please install fastsafetensors via `pip install fastsafetensors`\n"
    "\n"
    "[2000-01-01 00:00:00] Received sigquit from a child process. It usually means the child failed.\n"
    "[2000-01-01 00:00:00] kill_process_tree called: parent_pid=1000, include_parent=True, pid=1000\n"
)
ILLEGAL_ADDRESS_LOG = (
    "[aiter] -mllvm -amdgpu-coerce-illegal-types=1 is not supported by hipcc.\n"
    "[2000-01-01 00:00:00] Scheduler hit an exception: Traceback (most recent call last):\n"
    '  File "/sgl-workspace/sglang/python/sglang/srt/model_executor/runner_backend/full_cuda_graph_backend.py", line 182, '
    "in capture_one\n"
    "torch.AcceleratorError: HIP error: an illegal memory access was encountered\n"
    "Search for `hipErrorIllegalAddress' in https://docs.nvidia.com/cuda/cuda-runtime-api/group__HIPRT__TYPES.html for more "
    "information.\n"
    "\n"
    "Exception: Capture cuda graph failed: HIP error: an illegal memory access was encountered\n"
    "Search for `hipErrorIllegalAddress' in https://docs.nvidia.com/cuda/cuda-runtime-api/group__HIPRT__TYPES.html for more "
    "information.\n"
    "[2000-01-01 00:00:00] Received sigquit from a child process. It usually means the child failed.\n"
)
CAPTURE_INVALIDATED_LOG = (
    "Exception ignored in: <function CompiledKernel.__del__ at 0x7f0000000000>\n"
    "RuntimeError: Triton Error [HIP]:  Code: 900, Messsage: operation not permitted when stream is capturing\n"
    "[2000-01-01 00:00:00] Scheduler hit an exception: Traceback (most recent call last):\n"
    "RuntimeError: HIP runtime error: operation failed due to a previous error during capture. hip_check_error.hpp: 18in "
    "function: hip_check_error\n"
    "torch.AcceleratorError: HIP error: operation failed due to a previous error during capture\n"
    "Search for `hipErrorStreamCaptureInvalidated' in https://docs.nvidia.com/cuda/cuda-runtime-api/group__HIPRT__TYPES.html "
    "for more information.\n"
)
HIP_WARNING_THEN_EXCEPTION_LOG = (
    "UserWarning: HIP warning: an illegal memory access was encountered (Triggered internally at /pytorch/aten/src)\n"
    "torch.AcceleratorError: HIP error: an illegal memory access was encountered\n"
    "Search for `hipErrorIllegalAddress' in https://docs.nvidia.com/cuda/cuda-runtime-api/group__HIPRT__TYPES.html\n"
    "HIP kernel errors might be asynchronously reported at some other API call, so the stacktrace below might be incorrect.\n"
)
UNDEFINED_SYMBOL_LOG = (
    "Traceback (most recent call last):\n"
    "ImportError: /opt/sgl-kernel/common_ops.so: undefined symbol: _ZN4aiter8fmha_fwdEv\n"
)
PLAIN_LOG = "INFO server booted\nINFO request finished in 3.1s\nsegfault somewhere\n"
ENGINE_CAPACITY_LOG = (
    "(EngineCore pid=7) ERROR 01-01 00:00:00 [core.py:700] EngineCore failed to start.\n"
    "(EngineCore pid=7) ERROR 01-01 00:00:00 [core.py:700] ValueError: max_num_seqs (256) exceeds available Mamba cache "
    "blocks (237). Each decode sequence requires one Mamba cache block.\n"
    "(APIServer pid=1) RuntimeError: Engine core initialization failed. See root cause above.\n"
)
OUT_OF_MEMORY_LOG = "(VllmWorker pid=3) ERROR torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB\n"
#: SGLang 0.5.23 logs this line at every start and serves on: the parenthesised ImportError is a message, not a raise.
RESPONSES_API_SKIPPED_LOG = (
    "[2000-01-01 00:00:00] OpenAI Responses API (/v1/responses) disabled: OpenAIServingResponses init failed "
    "(ImportError: cannot import name 'ResponseFunctionShellToolCall' from 'openai.types.responses' "
    "(/opt/venv/lib/python3.12/site-packages/openai/types/responses/__init__.py))\n"
)


def _classify(*logs: str, returncode: int = 1):
    verdict = classify_test_failure(returncode=returncode, evidence=FailureEvidence(logs=logs))
    return verdict.failure_class, verdict.failure_reason


def test_a_refused_flag_is_a_candidate_failure_that_names_the_offending_line() -> None:
    failure_class, reason = _classify("stderr of the launcher", ARGPARSE_LOG)

    assert failure_class is FailureClass.CANDIDATE
    assert reason == (
        "serve_flag: launch_server.py: error: ambiguous option: --chunked-prefill could match "
        "--chunked-prefill-size, --chunked-prefill-with-prefix-cache"
    )


def test_a_flag_the_shared_table_already_knows_also_names_its_line() -> None:
    log = "launch_server.py: error: unrecognized arguments: --no-such-flag\n"

    assert _classify(log) == (
        FailureClass.CANDIDATE,
        "serve_flag: launch_server.py: error: unrecognized arguments: --no-such-flag",
    )


@pytest.mark.parametrize(
    "line",
    [
        "aiter/csrc/gemm.cu:88:5: error: use of undeclared identifier 'foo'",
        "kernel.cpp:3:2: error: argument to __builtin_bit_cast must be a constant expression",
        "gemm.hip:12:9: error: invalid conversion value 'x'",
    ],
)
def test_a_compiler_error_is_not_a_refused_flag(line: str) -> None:
    assert _classify(line + "\n") == (FailureClass.UNCLEAR, "no_known_signature")


def test_a_refused_evaluation_request_stays_unclear_and_shows_the_servers_message() -> None:
    failure_class, reason = _classify("", SERVER_LOG_WITH_BAD_REQUEST, LM_EVAL_STDERR)

    assert failure_class is FailureClass.UNCLEAR
    assert reason.startswith("lm_eval_http_400: ")
    assert "maximum context length is 5000 tokens" in reason


def test_an_evaluation_crash_whose_log_holds_a_refusal_names_the_refusal_and_stays_a_candidate_failure() -> None:
    log = eval_refusal_logs.EVAL_HEAD + eval_refusal_logs.CASCADE + eval_refusal_logs.EVAL_TAIL

    failure_class, reason = _classify(log)

    assert failure_class is FailureClass.CANDIDATE
    assert reason.startswith("lm_eval_http_400: ")
    assert "max_completion_tokens is too large: 4096" in reason and "at most 2304 completion tokens" in reason


def test_an_evaluation_crash_with_no_refusal_in_its_log_is_still_the_generic_end() -> None:
    log = eval_refusal_logs.CASCADE + eval_refusal_logs.EVAL_TAIL

    assert _classify(log) == (FailureClass.CANDIDATE, "eval_runtime_failure")


def test_a_400_in_the_server_access_log_alone_is_named_too() -> None:
    assert _classify(SERVER_LOG_WITH_BAD_REQUEST) == (
        FailureClass.UNCLEAR,
        'lm_eval_http_400: INFO:     127.0.0.1:40000 - "POST /v1/chat/completions HTTP/1.1" 400 Bad Request',
    )


def test_a_python_exception_stays_unclear_and_shows_its_last_error_line() -> None:
    assert _classify(PYTHON_EXCEPTION_LOG) == (
        FailureClass.UNCLEAR,
        "python_exception: AssertionError: M must be a multiple of 16, got 63",
    )


def test_an_exception_behind_a_process_prefix_is_found_as_well() -> None:
    failure_class, reason = _classify(VLLM_PREFIXED_EXCEPTION_LOG)

    assert failure_class is FailureClass.UNCLEAR
    assert reason.endswith("ValueError: 8 attention heads cannot be split into 3 shards")


def test_a_log_that_names_nothing_stays_no_known_signature() -> None:
    assert _classify(PLAIN_LOG) == (FailureClass.UNCLEAR, "no_known_signature")


def test_a_signature_the_shared_table_knows_wins_over_the_exception_line() -> None:
    log = PYTHON_EXCEPTION_LOG + "ModuleNotFoundError: No module named 'sglang_patch'\n"

    assert _classify(log) == (
        FailureClass.CANDIDATE,
        "import_error: ModuleNotFoundError: No module named 'sglang_patch'",
    )


def test_a_failed_import_is_a_candidate_failure_that_names_the_import_line() -> None:
    assert _classify("stderr of the launcher", FASTSAFETENSORS_LOG) == (
        FailureClass.CANDIDATE,
        "import_error: ImportError: Please install fastsafetensors via `pip install fastsafetensors`",
    )


def test_an_import_the_server_skipped_on_purpose_is_not_the_cause() -> None:
    skipped = "\n".join(FASTSAFETENSORS_LOG.splitlines()[:3]) + "\n"

    assert _classify(skipped) == (FailureClass.UNCLEAR, "no_known_signature")


def test_an_import_error_a_log_line_quotes_is_not_the_cause_of_a_crash_after_it() -> None:
    log = RESPONSES_API_SKIPPED_LOG + (
        "[2000-01-01 00:00:00 TP0] Scheduler hit an exception: Traceback (most recent call last):\n"
        "    os.rename(tmp_dir, final_dir)\n"
        "PermissionError: [Errno 13] Permission denied: '/cache/jit/tmp' -> '/cache/jit/final'\n"
    )

    assert _classify(log) == (
        FailureClass.UNCLEAR,
        "python_exception: PermissionError: [Errno 13] Permission denied: '/cache/jit/tmp' -> '/cache/jit/final'",
    )


def test_an_import_error_a_log_line_quotes_names_no_exception() -> None:
    assert _classify(RESPONSES_API_SKIPPED_LOG + PLAIN_LOG) == (FailureClass.UNCLEAR, "no_known_signature")


def test_a_failed_import_with_no_message_still_ends_as_the_bare_kind() -> None:
    assert _classify("Traceback (most recent call last):\n  raise ImportError(\nImportError:\n") == (
        FailureClass.CANDIDATE,
        "import_error",
    )


def test_a_kernel_that_faulted_is_a_runtime_error_that_names_the_fault_not_a_missing_kernel() -> None:
    assert _classify(ILLEGAL_ADDRESS_LOG) == (
        FailureClass.CANDIDATE,
        "hip_runtime_error: Exception: Capture cuda graph failed: HIP error: an illegal memory access was encountered",
    )


def test_a_graph_capture_that_was_invalidated_says_so_in_the_reason() -> None:
    assert _classify("stderr of the launcher", CAPTURE_INVALIDATED_LOG) == (
        FailureClass.CANDIDATE,
        "hip_runtime_error: torch.AcceleratorError: HIP error: operation failed due to a previous error during capture",
    )


def test_a_hip_runtime_error_prefers_the_exception_to_the_warning_before_it() -> None:
    assert _classify(HIP_WARNING_THEN_EXCEPTION_LOG)[1] == (
        "hip_runtime_error: torch.AcceleratorError: HIP error: an illegal memory access was encountered"
    )


def test_a_hip_runtime_error_with_only_the_token_quotes_the_line_that_names_it() -> None:
    reason = _classify("Search for `hipErrorLaunchFailure' in https://docs.nvidia.com/cuda/\n")[1]

    assert reason == "hip_runtime_error: Search for `hipErrorLaunchFailure' in https://docs.nvidia.com/cuda/"


HSA_QUEUE_ABORT_LINE = (
    ":0:rocdevice.cpp            :3020: 2245381405 us:  Callback: Queue 0x7f2b44400000 aborting with error : "
    "HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION: The agent attempted to access memory beyond the largest legal address. "
    "code: 0x29"
)
HSA_QUEUE_ABORT_LOG = (
    "[2000-01-01 00:00:00 TP0] Decode batch. #running-req: 64, #token: 70000, token usage: 0.21\n"
    + HSA_QUEUE_ABORT_LINE
    + "\nAborted (core dumped)\n"
)


def test_an_hsa_queue_abort_is_the_candidates_gpu_fault_that_quotes_the_abort_not_a_missing_kernel() -> None:
    assert _classify("stderr of the launcher", HSA_QUEUE_ABORT_LOG) == (
        FailureClass.CANDIDATE,
        "hip_runtime_error: " + HSA_QUEUE_ABORT_LINE,
    )
    assert log_causes.missing_hip_kernel(HSA_QUEUE_ABORT_LOG) is None


def test_a_server_the_runtime_aborted_for_a_memory_fault_is_a_runtime_error_that_quotes_the_fault() -> None:
    line = "Memory access fault by GPU node-2 (Agent handle: 0x3b0a) on address 0x1234000. Reason: Unknown."

    assert _classify(f"decoding\n{line}\nAborted\n") == (FailureClass.CANDIDATE, f"hip_runtime_error: {line}")


def test_an_absent_symbol_is_a_missing_kernel_that_names_the_symbol() -> None:
    assert _classify(UNDEFINED_SYMBOL_LOG) == (
        FailureClass.CANDIDATE,
        "hip_kernel_missing: ImportError: /opt/sgl-kernel/common_ops.so: undefined symbol: _ZN4aiter8fmha_fwdEv",
    )


def test_an_engine_capacity_error_names_its_line_and_decides_the_test() -> None:
    verdict = classify_test_failure(returncode=1, evidence=FailureEvidence(logs=(ENGINE_CAPACITY_LOG,)))

    assert verdict.failure_class is FailureClass.CANDIDATE
    assert verdict.failure_reason is not None
    assert verdict.failure_reason.startswith("engine_capacity: ")
    assert "exceeds available Mamba cache blocks (237)" in verdict.failure_reason
    assert decides_test(verdict)


def test_the_kv_cache_token_limit_is_an_engine_capacity_error() -> None:
    log = ENGINE_CAPACITY_LOG.replace(
        "max_num_seqs (256) exceeds available Mamba cache blocks (237). Each decode sequence requires one Mamba cache "
        "block.",
        "The model's max seq len (131072) is larger than the maximum number of tokens that can be stored in KV cache "
        "(65536).",
    )
    verdict = classify_test_failure(returncode=1, evidence=FailureEvidence(logs=(log,)))

    assert verdict.failure_class is FailureClass.CANDIDATE
    assert verdict.failure_reason == (
        "engine_capacity: (EngineCore pid=7) ERROR 01-01 00:00:00 [core.py:700] ValueError: The model's max seq len "
        "(131072) is larger than the maximum number of tokens that can be stored in KV cache (65536)."
    )


def test_a_card_short_of_free_memory_at_start_is_not_the_candidates() -> None:
    """Another process holding the card reads the same as the launch's utilization, so a fresh sandbox reruns it."""
    log = ENGINE_CAPACITY_LOG.replace(
        "max_num_seqs (256) exceeds available Mamba cache blocks (237). Each decode sequence requires one Mamba cache "
        "block.",
        "Free memory on device cuda:0 (5.2/191.5 GiB) on startup is less than desired GPU memory utilization "
        "(0.9, 172.4 GiB). Decrease GPU memory utilization or reduce GPU memory used by other processes.",
    )
    verdict = classify_test_failure(returncode=1, evidence=FailureEvidence(logs=(log,)))

    assert (verdict.failure_class, verdict.failure_reason) == (
        FailureClass.UNCLEAR,
        "python_exception: (APIServer pid=1) RuntimeError: Engine core initialization failed. See root cause above.",
    )


def test_another_resource_constraint_stays_the_bare_kind_and_does_not_decide_the_test() -> None:
    verdict = classify_test_failure(returncode=1, evidence=FailureEvidence(logs=(OUT_OF_MEMORY_LOG,)))

    assert (verdict.failure_class, verdict.failure_reason) == (FailureClass.CANDIDATE, "resource_constraint")
    assert not decides_test(verdict)


def test_a_port_taken_still_wins_over_a_refused_flag() -> None:
    log = ARGPARSE_LOG + "OSError: [Errno 98] error while attempting to bind on address: address already in use\n"

    assert _classify(log) == (FailureClass.INFRA, "port_in_use")


def test_a_cause_line_is_one_bounded_line() -> None:
    reason = _classify("launch_server.py: error: unrecognized arguments: " + "--x" * 400 + "\r\n")[1]

    assert "\n" not in reason and "\r" not in reason
    assert len(reason) <= len("serve_flag: ") + log_causes.CAUSE_CHARS


@pytest.mark.parametrize(
    ("reader", "log", "expected"),
    [
        (log_causes.argparse_error, ARGPARSE_LOG, "launch_server.py: error: ambiguous option:"),
        (log_causes.bad_request, LM_EVAL_STDERR, "API request failed with error message:"),
        (log_causes.python_exception, PYTHON_EXCEPTION_LOG, "AssertionError: M must be"),
        (
            log_causes.engine_capacity,
            ENGINE_CAPACITY_LOG,
            "max_num_seqs (256) exceeds available Mamba cache blocks (237)",
        ),
        (log_causes.import_error, FASTSAFETENSORS_LOG, "ImportError: Please install fastsafetensors"),
        (log_causes.hip_error, ILLEGAL_ADDRESS_LOG, "HIP error: an illegal memory access"),
        (log_causes.missing_hip_kernel, UNDEFINED_SYMBOL_LOG, "undefined symbol: _ZN4aiter8fmha_fwdEv"),
    ],
)
def test_each_reader_returns_the_line_that_names_the_cause_and_none_for_a_plain_log(reader, log, expected) -> None:
    assert expected in (reader(log) or "")
    assert reader(PLAIN_LOG) is None


def test_the_snapshot_failure_is_the_exception_the_dumps_traceback_ended_on() -> None:
    log = (
        '  File "/venv/torch/cuda/memory.py", line 1059, in _dump_snapshot\n'
        "    s = _snapshot()\n"
        "    return _C._cuda_memorySnapshot(None)\n"
        "RuntimeError: stoi\n"
        "Exception: Capture cuda graph failed: stoi\n"
    )

    assert log_causes.profiler_snapshot_failure(log) == "RuntimeError: stoi"


@pytest.mark.parametrize(
    "log",
    [
        '  File "/venv/torch/cuda/memory.py", line 1059, in _dump_snapshot\n'
        "[aiter] Registering 2820 cuda graph addresses\n"
        "RuntimeError: stoi\n",
        "Memory Usage is saved to cuda_graph_runner_memory_usage.pickle\nRuntimeError: stoi\n",
    ],
    ids=["a_line_of_another_process_inside_the_dumps_traceback", "a_log_without_the_dump"],
)
def test_a_log_that_does_not_end_the_dumps_traceback_on_its_exception_has_no_snapshot_failure(log: str) -> None:
    assert log_causes.profiler_snapshot_failure(log) is None


def test_an_exception_raised_with_no_message_is_the_error_a_log_ended_on() -> None:
    """``raise TimeoutError`` prints the bare name, dotted when the class is not a builtin."""
    log = 'Traceback (most recent call last):\n  File "/w/serve.py", line 3, in step\n    raise TimeoutError\nTimeoutError\n'
    dump = '  File "/venv/torch/cuda/memory.py", line 1059, in _dump_snapshot\n    s = _snapshot()\ntorch.OutOfMemoryError\n'

    assert log_causes.python_exception(log) == "TimeoutError"
    assert _classify(log) == (FailureClass.UNCLEAR, "python_exception: TimeoutError")
    assert log_causes.profiler_snapshot_failure(dump) == "torch.OutOfMemoryError"


def test_the_last_line_of_a_log_is_its_last_line_with_text() -> None:
    assert log_causes.last_line("INFO serving\nhandler still waiting \n \t\n\n") == "handler still waiting"
    assert log_causes.last_line("\n \n") == "" and log_causes.last_line("") == ""


# The four logs below are cut from servers that died on a candidate's patched code, their paths shortened: the files a
# test's patch lays sit in its farm (``/work/farm/site``) beside links to every other file of the package, so only the
# path below the import path tells a patched file from the rest.

#: A vLLM server that died importing a patched module that names an undefined decorator (the frames above it are links).
IMPORT_NAME_ERROR_SOURCE = "vllm/_aiter_ops.py"
IMPORT_NAME_ERROR_LOG = (
    "W1118 07:04:06.873385  280851 agent.cpp:157] Attempt to enable hip visibility for agent-6 which is not visible to "
    "HSA (ROCR)\n"
    "Traceback (most recent call last):\n"
    '  File "<frozen runpy>", line 198, in _run_module_as_main\n'
    '  File "/work/farm/site/vllm/entrypoints/cli/main.py", line 48, in main\n'
    "    import vllm.entrypoints.cli.preload\n"
    '  File "/work/farm/site/vllm/model_executor/layers/utils.py", line 13, in <module>\n'
    "    from vllm._aiter_ops import rocm_aiter_ops\n"
    '  File "/work/farm/site/vllm/_aiter_ops.py", line 1740, in <module>\n'
    "    @_hl_triton.jit\n"
    "     ^^^^^^^^^^\n"
    "NameError: name '_hl_triton' is not defined\n"
)
#: A vLLM engine core whose patched attention backend launched a Triton kernel with a configuration its
#: ``static_assert`` refuses, then the process that saw the engine core die.
STATIC_ASSERT_SOURCE = "vllm/v1/attention/backends/rocm_aiter_unified_attn.py"
_CORE = "(EngineCore pid=675062) ERROR 11-18 09:12:34 [core.py:1584]"
STATIC_ASSERT_LOG = (
    f"{_CORE} EngineCore failed to start.\n"
    f"{_CORE} Traceback (most recent call last):\n"
    f'{_CORE}   File "/work/farm/site/{STATIC_ASSERT_SOURCE}", line 527, in forward\n'
    f"{_CORE}     self.unified_attention(\n"
    f'{_CORE}   File "/usr/local/lib/python3.12/dist-packages/aiter/ops/triton/attention/unified_attention.py", '
    "line 1068, in _unified_attention_gfx950\n"
    f"{_CORE}     _unified_attention_kernel_gfx950[grid](\n"
    f'{_CORE}   File "/usr/local/lib/python3.12/dist-packages/triton/compiler/compiler.py", line 307, in compile\n'
    f"{_CORE}     module = src.make_ir(target, options, codegen_fns, module_map, context)\n"
    f"{_CORE}              ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\n"
    f"{_CORE} triton.compiler.errors.CompileTimeAssertionFailure: at 281:4:\n"
    f"{_CORE}     gl.static_assert(\n"
    f"{_CORE}     ^\n"
    f"{_CORE} NUM_BUFFERS must be 1 or 2\n"
    "Process EngineCore:\n"
    "Traceback (most recent call last):\n"
    '  File "/usr/lib/python3.12/multiprocessing/process.py", line 314, in _bootstrap\n'
    "    self.run()\n"
    '  File "/work/farm/site/vllm/v1/engine/utils.py", line 1473, in wait_for_engine_startup\n'
    "    raise RuntimeError(\n"
    "RuntimeError: Engine core initialization failed. See root cause above. Failed core proc(s): {}\n"
)
#: A vLLM engine core whose patched quantization layer logs inside the graph TorchDynamo compiles: Dynamo's own frames
#: hold no patched file, its message lists the compiled code's frames.
DYNAMO_SOURCE = "vllm/model_executor/layers/quantization/input_quant_fp8.py"
_DYNAMO = "(EngineCore pid=671394) ERROR 11-19 14:34:59 [core.py:1584]"
DYNAMO_LOG = (
    f"{_DYNAMO} Traceback (most recent call last):\n"
    f'{_DYNAMO}   File "/usr/local/lib/python3.12/dist-packages/torch/_dynamo/convert_frame.py", line 1493, in '
    "_fullgraph_capture_frame\n"
    f"{_DYNAMO}     raise e.with_traceback(None) from e.__cause__  # User compiler error\n"
    f"{_DYNAMO} torch._dynamo.exc.Unsupported: logging.Logger method not supported for non-export cases\n"
    f"{_DYNAMO}   Explanation: logging.Logger methods are not supported for non-export cases.\n"
    f"{_DYNAMO}   Hint: Add the logging method to `torch._dynamo.config.ignore_logging_functions`.\n"
    f"{_DYNAMO} \n"
    f"{_DYNAMO} from user code:\n"
    f'{_DYNAMO}    File "/work/farm/site/vllm/model_executor/models/qwen3.py", line 268, in forward\n'
    f"{_DYNAMO}     hidden_states, residual = layer(positions, hidden_states, residual)\n"
    f'{_DYNAMO}   File "/work/farm/site/{DYNAMO_SOURCE}", line 171, in forward_hip\n'
    f'{_DYNAMO}     logger.info_once("b05: aiter group quant with transpose_scale (col-major As)")\n'
    f"{_DYNAMO} \n"
    f"{_DYNAMO} Set TORCHDYNAMO_VERBOSE=1 for the internal stack trace.\n"
)
#: A vLLM worker whose patched decode kernel builder fails its own assertion.
ASSERTION_SOURCE = "vllm/models/deepseek_v41/amd/mono/layer.py"
_WORKER = "(Worker_TP1 pid=76291) ERROR 11-19 08:07:52 [multiproc_executor.py:1189]"
ASSERTION_LOG = (
    f"{_WORKER} Traceback (most recent call last):\n"
    f'{_WORKER}   File "/work/farm/site/vllm/models/deepseek_v41/amd/mono_decode.py", line 210, in forward\n'
    f"{_WORKER}     k1, k2 = self.kernels(M, ratio, fold, index)\n"
    f'{_WORKER}   File "/work/farm/site/{ASSERTION_SOURCE}", line 88, in kernels\n'
    f"{_WORKER}     self._kernels[key] = (build_mono_k1(b), build_mono_k2(k2))\n"
    f'{_WORKER}   File "/work/farm/site/{ASSERTION_SOURCE}", line 41, in build_mono_k1\n'
    f"{_WORKER}     assert GATE0 + s <= BLOCKS\n"
    f"{_WORKER}            ^^^^^^^^^^^^^^^^^^^\n"
    f"{_WORKER} AssertionError\n"
)


def test_each_traceback_is_read_with_its_own_lines_when_another_process_writes_after_it() -> None:
    engine_core, launcher = log_causes.python_tracebacks(STATIC_ASSERT_LOG)

    assert engine_core.files[0] == f"/work/farm/site/{STATIC_ASSERT_SOURCE}" and len(engine_core.files) == 3
    assert engine_core.exception == "CompileTimeAssertionFailure"
    assert engine_core.line == "triton.compiler.errors.CompileTimeAssertionFailure: at 281:4:"
    assert (launcher.exception, launcher.files[-1]) == ("RuntimeError", "/work/farm/site/vllm/v1/engine/utils.py")


def test_the_code_dynamo_was_compiling_counts_among_the_frames() -> None:
    (traceback,) = log_causes.python_tracebacks(DYNAMO_LOG)

    assert traceback.exception == "Unsupported"
    assert traceback.files[-1] == f"/work/farm/site/{DYNAMO_SOURCE}"


def test_a_logged_traceback_whose_frames_follow_on_bare_lines_is_read() -> None:
    (traceback,) = log_causes.python_tracebacks(ILLEGAL_ADDRESS_LOG)

    assert traceback.files[0].endswith("/full_cuda_graph_backend.py")
    assert traceback.exception == "AcceleratorError"


def test_an_exception_with_no_message_and_chained_tracebacks_are_read_apart() -> None:
    log = (
        f"{ASSERTION_LOG}"
        "\n"
        "During handling of the above exception, another exception occurred:\n"
        "\n"
        "Traceback (most recent call last):\n"
        '  File "/work/farm/site/vllm/v1/executor/multiproc_executor.py", line 1189, in worker_busy_loop\n'
        "KeyError: 'k1'\n"
    )

    assert [(t.exception, t.line) for t in log_causes.python_tracebacks(log)] == [
        ("AssertionError", "AssertionError"),
        ("KeyError", "KeyError: 'k1'"),
    ]


def test_a_traceback_that_ends_on_no_exception_is_left_out() -> None:
    log = (
        "Traceback (most recent call last):\n"
        f'  File "/work/farm/site/{ASSERTION_SOURCE}", line 41, in build_mono_k1\n'
        "INFO 01-01 00:00:00 serving on port 8000\n"
    )

    assert log_causes.python_tracebacks(log) == []
