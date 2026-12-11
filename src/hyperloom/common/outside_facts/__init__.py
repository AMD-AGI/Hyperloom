# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Facts about projects outside this repository that more than one of our readers depends on, each stated once.

aiter, SGLang, vLLM, PyTorch, the HIP runtime, argparse, Transformers and InferenceX decide these; we only repeat them.
Their values are not written here: they are read from the rule pack (``hyperloom.common.outside_facts.rule_pack``),
where each fact carries the project that owns it, the reason it exists and its examples. This package binds each fact
to the name the readers import, so a reader in ``hyperloom.measure``, ``hyperloom.common``, ``hyperloom.sandbox`` or
``hyperloom_multibranch.toolbox`` never holds a copy. The pack is loaded when this package is first imported, because
the readers build module-level patterns from these values; a pack that cannot be used stops that import, naming the
entry. The package lives in ``hyperloom.common`` because that is the one layer all of those readers may import.

A YAML data file (``profile_*.yaml``) cannot import it and is pinned to it by a test instead.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

from hyperloom.common.outside_facts.component_layout import ComponentLayoutSpec
from hyperloom.common.outside_facts.kernel_knob import KernelKnobSpec
from hyperloom.common.outside_facts.rule_pack import default_pack

__all__ = [
    "AIPERF_CONTEXT_OVERFLOW",
    "AIPERF_ERROR_CLASS_KEY",
    "AIPERF_ERROR_KEY",
    "AIPERF_EXPORT_DIR",
    "AIPERF_EXPORT_FILE",
    "AIPERF_INVALID_REPLY_ERROR",
    "AIPERF_METADATA_KEY",
    "AIPERF_METRICS_KEY",
    "AIPERF_PHASE_KEY",
    "AIPERF_PROFILING_PHASE",
    "AITER_DEVELOP_MODE",
    "AITER_INSTALL_MODE_FILE",
    "AITER_LOG_TUNED_CONFIG_ENV",
    "AITER_META_DIR_ENV",
    "AITER_META_MARKER_DIR",
    "AITER_META_WHEEL_DIR",
    "AITER_TUNED_HIT",
    "AITER_TUNED_HIT_MARKER",
    "ARGPARSE_INVALID_CHOICE",
    "ARGPARSE_UNRECOGNIZED_ARGUMENTS_RE",
    "CONTEXT_LENGTH_FLAGS",
    "DRM_CLASS_ROOT",
    "DRM_CLIENT_ID_KEY",
    "DRM_DEVICE_DIR",
    "DRM_FDINFO_DIR",
    "DRM_FD_DIR",
    "DRM_RENDER_NODE_PREFIX",
    "DRM_VRAM_KEY",
    "DRM_VRAM_TOTAL_FILE",
    "DRM_VRAM_USED_FILE",
    "ENV_CONC",
    "ENV_EP",
    "ENV_EVAL_ONLY",
    "ENV_ISL",
    "ENV_EVAL_LIMIT",
    "ENV_EVAL_TASKS",
    "ENV_EVAL_TOKENIZED_REQUESTS",
    "ENV_MAX_MODEL_LEN",
    "ENV_NUM_PROMPTS",
    "ENV_NUM_WARMUPS",
    "ENV_OSL",
    "ENV_RANDOM_RANGE_RATIO",
    "ENV_RUN_EVAL",
    "ENV_TP",
    "HIP_ERROR_PREFIX",
    "HIP_GRAPH_PACKET_CAPTURE_ENV",
    "HIP_GRAPH_PACKET_CAPTURE_NODE_BY_NODE",
    "HIP_NO_BINARY_FOR_GPU",
    "HIP_NO_KERNEL_IMAGE",
    "HIP_UNDEFINED_SYMBOL",
    "HSA_STATUS_ERROR",
    "HUB_RATE_LIMITED",
    "INITIAL_PID_NAMESPACE",
    "KFD_NODES",
    "KFD_NODE_GPU_ID",
    "KFD_NODE_PROPERTIES",
    "KFD_PROCESSES",
    "KFD_QUEUES",
    "KFD_QUEUE_GPU_ID",
    "KFD_RENDER_MINOR_KEY",
    "KFD_ROOT",
    "KFD_VRAM_PREFIX",
    "LLAMACPP_BACKEND_OPS",
    "LONG_CONTEXT_CHECK",
    "LONG_CONTEXT_TOUCH",
    "NATIVE_AUX_MODEL_FLAGS",
    "NATIVE_SERVING",
    "SERVED_PACKAGE",
    "NATIVE_TIMING_LINES",
    "PID_NAMESPACE_LINK",
    "PY_IMPORT_ERROR",
    "PY_MODULE_NOT_FOUND_ERROR",
    "ROCR_VISIBLE_DEVICES_ENV",
    "SGLANG_CUDA_GRAPH_CAPTURE_END",
    "SGLANG_IMAGE_AITER_CONFIGS",
    "SGLANG_IMAGE_WORKSPACE",
    "TORCH_MEMORY_SNAPSHOT_FRAME",
    "TORCH_SYMBOLIZE_BY_LOADER",
    "TORCH_SYMBOLIZE_MODE_ENV",
    "TRANSFORMERS_DOES_NOT_RECOGNIZE",
    "TRANSFORMERS_UNKNOWN_ARCHITECTURE",
    "TUNABLEOP_ENABLED_ENV",
    "TUNABLEOP_TABLE_ENV",
    "TUNABLEOP_TUNING_ENV",
    "TUNED_LIBTYPE_COLUMN",
    "UPSTREAM_PR_REPOS",
    "UPSTREAM_PR_REPO_OF",
    "component_layouts",
    "kernel_knobs",
    "spaced",
]

_PACK = default_pack()


def component_layouts() -> Mapping[str, ComponentLayoutSpec]:
    """The layout of every component the pack describes, by the name a recipe calls the component."""
    return MappingProxyType(
        {
            "sglang": _PACK.component_layout("component_layout_sglang"),
            "vllm": _PACK.component_layout("component_layout_vllm"),
            "aiter": _PACK.component_layout("component_layout_aiter"),
            "atom": _PACK.component_layout("component_layout_atom"),
            "xdit": _PACK.component_layout("component_layout_xdit"),
            "triton": _PACK.component_layout("component_layout_triton"),
            "torch": _PACK.component_layout("component_layout_torch"),
            "sgl_kernel": _PACK.component_layout("component_layout_sgl_kernel"),
            "flydsl": _PACK.component_layout("component_layout_flydsl"),
            "llamacpp": _PACK.component_layout("component_layout_llamacpp"),
            "custom": _PACK.component_layout("component_layout_custom"),
        }
    )


def kernel_knobs() -> Mapping[str, KernelKnobSpec]:
    """Every kernel knob the pack describes, in its order, by the name a sweep is asked for it by."""
    return MappingProxyType(_PACK.kernel_knobs())


#: How llama.cpp's test-backend-ops is driven and read (the pack's ``llamacpp_backend_ops_bench``), by role.
LLAMACPP_BACKEND_OPS: Mapping[str, str] = MappingProxyType(
    _PACK.names(
        "llamacpp_backend_ops_bench",
        "executable",
        "mode",
        "backend",
        "enum_header",
        "op_enum",
        "type_enum",
        "op_prefix",
        "type_prefix",
        "activation_type",
    )
)

#: What a server built from its checkout gives a specialist to read, by component and role: where its options are
#: defined and how one entry starts, the command that prints them, the words of the log lines that time a request and
#: count its accepted draft tokens, and the host side of its decode loop.
NATIVE_SERVING: Mapping[str, Mapping[str, str]] = MappingProxyType(
    {
        "llamacpp": MappingProxyType(
            _PACK.names(
                "native_serving_llamacpp",
                "option_table",
                "option_entry",
                "help_command",
                "request_timing",
                "speculative_stats",
                "host_loop",
            )
        )
    }
)

#: What a framework checkout that is the served model gives a specialist to read, by framework: the file and key path
#: of its execution knobs and their names, its programs, its deployment document and request-queue key, and the
#: command that lists the server's own flags.
SERVED_PACKAGE: Mapping[str, Mapping[str, str]] = MappingProxyType(
    {
        "loom": MappingProxyType(
            _PACK.names(
                "served_package_loom",
                "card",
                "execution",
                "execution_keys",
                "programs",
                "deployment_document",
                "request_queue",
                "help_command",
            )
        )
    }
)

#: Every spelling of the launch flag that names an auxiliary model file (a draft model, a speculative head) of a
#: server built from its checkout, the one its help leads with first, by component.
NATIVE_AUX_MODEL_FLAGS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {"llamacpp": tuple(_PACK.names("native_serving_llamacpp", "aux_model_flags")["aux_model_flags"].split())}
)

#: The log lines of ``NATIVE_SERVING``'s ``request_timing`` and ``speculative_stats``, in that order, as the patterns a
#: reader takes them from a server log by, by component.
NATIVE_TIMING_LINES: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "llamacpp": (
            _PACK.pattern("native_request_timing_llamacpp"),
            _PACK.pattern("native_speculative_stats_llamacpp"),
        )
    }
)

_meta = _PACK.names("aiter_meta_dir", "variable", "wheel_dir", "marker_dir", "install_mode_file", "develop_mode")
AITER_META_DIR_ENV = _meta["variable"]
AITER_META_WHEEL_DIR = _meta["wheel_dir"]
AITER_META_MARKER_DIR = _meta["marker_dir"]
AITER_INSTALL_MODE_FILE = _meta["install_mode_file"]
AITER_DEVELOP_MODE = _meta["develop_mode"]

TUNED_LIBTYPE_COLUMN = _PACK.names("aiter_tuned_row_columns", "libtype_column")["libtype_column"]

#: The GitHub repository (``owner/name``) whose pull requests upstream_pr_search may search, by the project's key in the
#: pack, which is the component's name for a component built from its checkout.
UPSTREAM_PR_REPO_OF: Mapping[str, str] = MappingProxyType(
    _PACK.names("upstream_pr_repos", "sglang", "vllm", "aiter", "pytorch", "llamacpp", "atom")
)
UPSTREAM_PR_REPOS = tuple(UPSTREAM_PR_REPO_OF.values())

AITER_LOG_TUNED_CONFIG_ENV = _PACK.names("aiter_log_tuned_config", "env")["env"]
AITER_TUNED_HIT = _PACK.pattern("aiter_tuned_hit")
AITER_TUNED_HIT_MARKER = _PACK.pattern("aiter_tuned_hit_marker")

SGLANG_CUDA_GRAPH_CAPTURE_END = _PACK.pattern("sglang_cuda_graph_capture_end")

# The entries keep the ids they had while the short-prompt check also read them, so a pack written then still loads.
LONG_CONTEXT_CHECK = _PACK.names("short_prompt_check", "always_purposes")
LONG_CONTEXT_TOUCH = _PACK.pattern("short_prompt_touch")

_image = _PACK.names("sglang_image_layout", "workspace", "aiter_configs")
SGLANG_IMAGE_WORKSPACE = _image["workspace"]
SGLANG_IMAGE_AITER_CONFIGS = f"{SGLANG_IMAGE_WORKSPACE}/{_image['aiter_configs']}"

_context = _PACK.names("context_length_flags", "sglang", "vllm")
CONTEXT_LENGTH_FLAGS = (_context["sglang"], _context["vllm"])

HIP_UNDEFINED_SYMBOL = _PACK.pattern("hip_undefined_symbol")
HIP_NO_KERNEL_IMAGE = _PACK.pattern("hip_no_kernel_image")
HIP_NO_BINARY_FOR_GPU = _PACK.pattern("hip_no_binary_for_gpu")
HSA_STATUS_ERROR = _PACK.pattern("hsa_status_error")
HIP_ERROR_PREFIX = _PACK.pattern("hip_error_prefix")
ARGPARSE_UNRECOGNIZED_ARGUMENTS_RE = _PACK.pattern("argparse_unrecognized_arguments")
ARGPARSE_INVALID_CHOICE = _PACK.pattern("argparse_invalid_choice")
TRANSFORMERS_UNKNOWN_ARCHITECTURE = _PACK.pattern("transformers_unknown_architecture")
TRANSFORMERS_DOES_NOT_RECOGNIZE = _PACK.pattern("transformers_does_not_recognize")

_import_errors = _PACK.names("python_import_errors", "import_error", "module_not_found_error")
PY_IMPORT_ERROR = _import_errors["import_error"]
PY_MODULE_NOT_FOUND_ERROR = _import_errors["module_not_found_error"]

_graph_replay = _PACK.env_default("hip_graph_packet_capture")
HIP_GRAPH_PACKET_CAPTURE_ENV = _graph_replay.name
HIP_GRAPH_PACKET_CAPTURE_NODE_BY_NODE = _graph_replay.value

_symbolize = _PACK.env_default("torch_symbolize_mode")
TORCH_SYMBOLIZE_MODE_ENV = _symbolize.name
TORCH_SYMBOLIZE_BY_LOADER = _symbolize.value
TORCH_MEMORY_SNAPSHOT_FRAME = _PACK.pattern("torch_memory_snapshot_frame")

ROCR_VISIBLE_DEVICES_ENV = _PACK.names("rocr_visible_devices", "env")["env"]

_kfd = _PACK.names(
    "kfd_process_listing",
    "root",
    "processes",
    "nodes",
    "node_gpu_id",
    "queues",
    "queue_gpu_id",
    "vram_prefix",
    "node_properties",
    "render_minor_key",
)
KFD_ROOT = _kfd["root"]
KFD_PROCESSES = _kfd["processes"]
KFD_NODES = _kfd["nodes"]
KFD_NODE_GPU_ID = _kfd["node_gpu_id"]
KFD_QUEUES = _kfd["queues"]
KFD_QUEUE_GPU_ID = _kfd["queue_gpu_id"]
KFD_VRAM_PREFIX = _kfd["vram_prefix"]
KFD_NODE_PROPERTIES = _kfd["node_properties"]
KFD_RENDER_MINOR_KEY = _kfd["render_minor_key"]

_drm = _PACK.names("drm_fdinfo", "fd_dir", "fdinfo_dir", "render_node_prefix", "client_id_key", "vram_key")
DRM_FD_DIR = _drm["fd_dir"]
DRM_FDINFO_DIR = _drm["fdinfo_dir"]
DRM_RENDER_NODE_PREFIX = _drm["render_node_prefix"]
DRM_CLIENT_ID_KEY = _drm["client_id_key"]
DRM_VRAM_KEY = _drm["vram_key"]

_vram = _PACK.names("amdgpu_vram_counters", "root", "device", "vram_used", "vram_total")
DRM_CLASS_ROOT = _vram["root"]
DRM_DEVICE_DIR = _vram["device"]
DRM_VRAM_USED_FILE = _vram["vram_used"]
DRM_VRAM_TOTAL_FILE = _vram["vram_total"]

_pid_namespace = _PACK.names("linux_pid_namespace", "link", "initial")
PID_NAMESPACE_LINK = _pid_namespace["link"]
INITIAL_PID_NAMESPACE = _pid_namespace["initial"]

_tunableop = _PACK.names("pytorch_tunableop_env", "enabled", "tuning", "table")
TUNABLEOP_ENABLED_ENV = _tunableop["enabled"]
TUNABLEOP_TUNING_ENV = _tunableop["tuning"]
TUNABLEOP_TABLE_ENV = _tunableop["table"]

_inferencex = _PACK.names(
    "inferencex_benchmark_envs",
    "isl",
    "osl",
    "random_range_ratio",
    "conc",
    "run_eval",
    "eval_only",
    "num_prompts",
    "num_warmups",
    "max_model_len",
    "tp",
    "ep",
    "eval_tasks",
    "eval_limit",
    "eval_tokenized_requests",
)
ENV_ISL = _inferencex["isl"]
ENV_OSL = _inferencex["osl"]
ENV_RANDOM_RANGE_RATIO = _inferencex["random_range_ratio"]
ENV_CONC = _inferencex["conc"]
ENV_RUN_EVAL = _inferencex["run_eval"]
ENV_EVAL_ONLY = _inferencex["eval_only"]
ENV_NUM_PROMPTS = _inferencex["num_prompts"]
ENV_NUM_WARMUPS = _inferencex["num_warmups"]
ENV_MAX_MODEL_LEN = _inferencex["max_model_len"]
ENV_TP = _inferencex["tp"]
ENV_EP = _inferencex["ep"]
ENV_EVAL_TASKS = _inferencex["eval_tasks"]
ENV_EVAL_LIMIT = _inferencex["eval_limit"]
ENV_EVAL_TOKENIZED_REQUESTS = _inferencex["eval_tokenized_requests"]

_aiperf_export = _PACK.names(
    "aiperf_request_export",
    "dir",
    "file",
    "metadata",
    "metrics",
    "error",
    "error_class",
    "phase",
    "profiling_phase",
)
AIPERF_EXPORT_DIR = _aiperf_export["dir"]
AIPERF_EXPORT_FILE = _aiperf_export["file"]
AIPERF_METADATA_KEY = _aiperf_export["metadata"]
AIPERF_METRICS_KEY = _aiperf_export["metrics"]
AIPERF_ERROR_KEY = _aiperf_export["error"]
AIPERF_ERROR_CLASS_KEY = _aiperf_export["error_class"]
AIPERF_PHASE_KEY = _aiperf_export["phase"]
AIPERF_PROFILING_PHASE = _aiperf_export["profiling_phase"]

AIPERF_INVALID_REPLY_ERROR = _PACK.names("aiperf_invalid_reply", "error_class")["error_class"]

HUB_RATE_LIMITED = _PACK.pattern("hub_rate_limited")
AIPERF_CONTEXT_OVERFLOW = _PACK.pattern("aiperf_context_overflow")


def spaced(phrase: str) -> str:
    """Regular-expression source for ``phrase`` in which each run of whitespace matches any run of whitespace."""
    return r"\s+".join(phrase.split())
