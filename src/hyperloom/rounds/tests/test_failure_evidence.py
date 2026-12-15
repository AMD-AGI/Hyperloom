# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The engine-capacity reading and the class each inference_suite failed step is recorded under."""

from __future__ import annotations

import pytest

from hyperloom.common.failure_signature import ARGV_INVALID, is_engine_capacity_error

_MAMBA_CAPACITY_LINE = (
    "(EngineCore pid=7) ValueError: max_num_seqs (256) exceeds available Mamba cache blocks (237). "
    "Each decode sequence requires one Mamba cache block, so CUDA graph capture cannot proceed. "
    "Please lower max_num_seqs to at most 237 or increase gpu_memory_utilization."
)
_KV_MEMORY_LINE = (
    "ValueError: To serve at least one request with the model's max seq len (262144), (24.5 GiB KV cache is "
    "needed, which is larger than the available KV cache memory (9.1 GiB). Try increasing "
    "`gpu_memory_utilization` or decreasing `max_model_len` when initializing the engine."
)
_KV_EMPTY_LINE = (
    "ValueError: No available memory for the cache blocks. Try increasing `gpu_memory_utilization` "
    "when initializing the engine."
)
_KV_TOKENS_LINE = (
    "ValueError: The model's max seq len (131072) is larger than the maximum number of tokens that can be stored "
    "in KV cache (65536). Try increasing `gpu_memory_utilization` or decreasing `max_model_len` when initializing "
    "the engine."
)
_FREE_DEVICE_MEMORY_LINE = (
    "ValueError: Free memory on device (10.2/191.98 GiB) on startup is less than desired GPU memory utilization "
    "(0.9, 172.78 GiB). Decrease GPU memory utilization or reduce GPU memory used by other processes."
)


@pytest.mark.parametrize("text", [_MAMBA_CAPACITY_LINE, _KV_MEMORY_LINE, _KV_EMPTY_LINE, _KV_TOKENS_LINE])
def test_an_engine_capacity_error_is_recognised(text):
    assert is_engine_capacity_error(text)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "RuntimeError: HIP out of memory. Tried to allocate 10.54 GiB",
        "hipErrorNoBinaryForGpu: no kernel image is available for execution on the device",
        "Transformers does not recognize this architecture",
        "INFO max_num_seqs=256 gpu_memory_utilization=0.9",
        _FREE_DEVICE_MEMORY_LINE,
    ],
)
def test_engine_capacity_error_ignores_other_failures(text):
    assert not is_engine_capacity_error(text)


class TestFailedStepClasses:
    def test_every_failed_step_has_a_class(self):
        from inference_suite.contracts import FailedStep

        from hyperloom.rounds.failed_step import failed_step_error_class

        classes = {step: failed_step_error_class(step) for step in FailedStep}
        assert all(classes.values())
        assert len(set(classes.values())) == len(FailedStep)

    def test_action_owned_steps_are_not_mapped_twice(self):
        from hyperloom.rounds.failure_evidence import FAILED_STEP_ERROR_CLASSES
        from hyperloom.rounds.round_stops import STOPPED_BY_FAILED_STEP

        assert not set(STOPPED_BY_FAILED_STEP) & set(FAILED_STEP_ERROR_CLASSES)

    def test_replaced_failures_keep_their_class(self):
        from inference_suite.contracts import FailedStep

        from hyperloom.rounds.failed_step import failed_step_error_class
        from hyperloom.common.failure_signature import SERVE_FLAG
        from hyperloom.rounds.round_stops import STOPPED_BY_THE_RUN

        assert failed_step_error_class(FailedStep.FLAG_UNKNOWN) == ARGV_INVALID
        assert failed_step_error_class(FailedStep.GOLDEN_OWNED_TOUCHED) == SERVE_FLAG
        assert failed_step_error_class(FailedStep.SERVER_EXITED_BEFORE_READY) == "server_init_dead"
        assert failed_step_error_class(FailedStep.SERVER_STALLED) == "detokenizer_stall"
        assert failed_step_error_class(FailedStep.CLIENT_OUTPUT_MISSING) == "benchmark_report_missing"
        assert failed_step_error_class(FailedStep.CONFIG_INVALID) == "yaml_build_error"
        assert failed_step_error_class(FailedStep.GPUS_UNAVAILABLE) == "host_gpus_unavailable"
        for step in (FailedStep.DEADLINE_EXHAUSTED, FailedStep.CANCELLED):
            assert failed_step_error_class(step) in STOPPED_BY_THE_RUN

    def test_a_capacity_error_in_the_detail_of_a_server_that_exited_before_ready_is_engine_capacity(self):
        from inference_suite.contracts import FailedStep

        from hyperloom.rounds.failed_step import failed_step_error_class

        detail = "ValueError: max_num_seqs (256) exceeds available Mamba cache blocks (237)."

        assert failed_step_error_class(FailedStep.SERVER_EXITED_BEFORE_READY, detail) == "engine_capacity"
        assert (
            failed_step_error_class(FailedStep.SERVER_EXITED_BEFORE_READY, "KeyError: 'qwen3_moe'")
            == "server_init_dead"
        )
        assert failed_step_error_class(FailedStep.SERVER_DIED, detail) == FailedStep.SERVER_DIED.value

    def test_a_broken_pin_is_a_failure_of_its_own_class(self):
        from inference_suite.contracts import FailedStep

        from hyperloom.rounds.failed_step import failed_step_error_class

        assert failed_step_error_class(FailedStep.PINNED_ARG_CHANGED) == "pinned_arg_changed"


class TestTheSuitePathClasses:
    def test_a_client_or_timeout_step_is_its_own_class(self):
        from inference_suite.contracts import FailedStep

        from hyperloom.rounds.failed_step import failed_step_error_class

        for step in (FailedStep.CLIENT_FAILED, FailedStep.ROUND_TIMEOUT):
            assert failed_step_error_class(step) == step.value
