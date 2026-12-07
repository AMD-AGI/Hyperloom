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
from hyperloom.measure.failures import FailureClass, FailureEvidence, classify_test_failure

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


def _classify(*logs: str, returncode: int = 1):
    verdict = classify_test_failure(returncode=returncode, evidence=FailureEvidence(logs=logs))
    return verdict.failure_class, verdict.failure_reason


def test_a_400_in_the_server_access_log_alone_is_named_too() -> None:
    assert _classify(SERVER_LOG_WITH_BAD_REQUEST) == (
        FailureClass.UNCLEAR,
        'lm_eval_http_400: INFO:     127.0.0.1:40000 - "POST /v1/chat/completions HTTP/1.1" 400 Bad Request',
    )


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


def test_an_absent_symbol_is_a_missing_kernel_that_names_the_symbol() -> None:
    assert _classify(UNDEFINED_SYMBOL_LOG) == (
        FailureClass.CANDIDATE,
        "hip_kernel_missing: ImportError: /opt/sgl-kernel/common_ops.so: undefined symbol: _ZN4aiter8fmha_fwdEv",
    )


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


def test_a_logged_traceback_whose_frames_follow_on_bare_lines_is_read() -> None:
    (traceback,) = log_causes.python_tracebacks(ILLEGAL_ADDRESS_LOG)

    assert traceback.files[0].endswith("/full_cuda_graph_backend.py")
    assert traceback.exception == "AcceleratorError"


def test_a_traceback_that_ends_on_no_exception_is_left_out() -> None:
    log = (
        "Traceback (most recent call last):\n"
        f'  File "/work/farm/site/{ASSERTION_SOURCE}", line 41, in build_mono_k1\n'
        "INFO 01-01 00:00:00 serving on port 8000\n"
    )

    assert log_causes.python_tracebacks(log) == []
