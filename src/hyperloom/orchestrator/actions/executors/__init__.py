# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Concrete ActionRunner implementations."""

from ._proposal_identity import content_fingerprint, controls_of, is_executable, normalize_proposal
from .baseline import baseline_executor
from .explore import explore_executor
from .report import report_executor
from .session_breakdown import session_breakdown_executor
from .target_analysis import TargetAnalysisExecutor
from .workload._workload_envs import (
    QUALITY_REF_WRITE_ENV,
    BenchmarkTarget,
    LaunchLayer,
    MaterializeOptions,
    PromptDatasetError,
    WorkloadShape,
    default_baseline_config,
    materialize_benchmark_config,
)
from ._accuracy_gate import SCRIPTABLE_QUALITY_LIMITS, quality_gate_passed
from .grid._grid_base import GridVariant, VariantResult, grid_run_dirs, variant_slot
from .grid._grid_runner import _run_grid_warmup_enabled as run_grid_warmup_enabled
from .grid._grid_runner import GridLaunch, GridRecipe, GridStop, run_grid, teardown_variant_server
from .serving._server_lifecycle import resolve_lifecycle_params
from ._subprocess_kill import (
    BOOT_BUDGET_ENV,
    COOPERATIVE_REAP_BUDGET_SEC,
    ORCHESTRATOR_CANCELLED_RETURNCODE,
    SESSION_TIME_EXHAUSTED_RETURNCODE,
    RoundWatch,
    run_with_session_kill,
)
from .workload._agentx_checkpoint import CHECKPOINT_ARTIFACT_NAME, AgentxCheckpoint
from .workload._agentx_prefix_cache import PREFIX_CACHE_OFF_ERROR_CLASS, refuse_cacheless_agentx_baseline
from ._failed_step import failed_step_error_class
from ._round_folder import RoundFolder, is_round_folder, read_round_launch
from ._suite.config import fixed_workload
from ._suite.rounds import (
    SERVER_CPUS_ENV,
    TOOL_CACHE_ENV,
    SuiteRoundRefused,
    external_agentx_config,
    staged_tool_cache,
)
from .explore_prefilter.spec_decode_golden import (
    GOLDEN_ACCEPTANCE_REFUSAL,
    GoldenLookup,
    golden_acceptance_refusal,
    session_golden_lookup,
)
from .framework_change._spec_decode_context_copy import CONTEXT_COPY_REFUSAL, context_copy_refusal
from .framework_change._spec_decode_pin import (
    SpeculativeDecodingPinnedError,
    declared_acceptance_reason,
    refuse_unpinned_speculative_change,
    speculative_pin_reason,
)

__all__ = [
    "BOOT_BUDGET_ENV",
    "PREFIX_CACHE_OFF_ERROR_CLASS",
    "CONTEXT_COPY_REFUSAL",
    "GOLDEN_ACCEPTANCE_REFUSAL",
    "GoldenLookup",
    "BenchmarkTarget",
    "COOPERATIVE_REAP_BUDGET_SEC",
    "GridLaunch",
    "GridRecipe",
    "GridStop",
    "AgentxCheckpoint",
    "CHECKPOINT_ARTIFACT_NAME",
    "GridVariant",
    "LaunchLayer",
    "MaterializeOptions",
    "ORCHESTRATOR_CANCELLED_RETURNCODE",
    "PromptDatasetError",
    "QUALITY_REF_WRITE_ENV",
    "RoundFolder",
    "RoundWatch",
    "SCRIPTABLE_QUALITY_LIMITS",
    "SESSION_TIME_EXHAUSTED_RETURNCODE",
    "SpeculativeDecodingPinnedError",
    "SERVER_CPUS_ENV",
    "SuiteRoundRefused",
    "TOOL_CACHE_ENV",
    "TargetAnalysisExecutor",
    "VariantResult",
    "WorkloadShape",
    "baseline_executor",
    "content_fingerprint",
    "controls_of",
    "context_copy_refusal",
    "golden_acceptance_refusal",
    "default_baseline_config",
    "explore_executor",
    "failed_step_error_class",
    "external_agentx_config",
    "fixed_workload",
    "grid_run_dirs",
    "is_executable",
    "is_round_folder",
    "materialize_benchmark_config",
    "normalize_proposal",
    "quality_gate_passed",
    "read_round_launch",
    "declared_acceptance_reason",
    "refuse_cacheless_agentx_baseline",
    "refuse_unpinned_speculative_change",
    "report_executor",
    "resolve_lifecycle_params",
    "run_grid",
    "run_grid_warmup_enabled",
    "run_with_session_kill",
    "session_breakdown_executor",
    "staged_tool_cache",
    "session_golden_lookup",
    "speculative_pin_reason",
    "teardown_variant_server",
    "variant_slot",
]
