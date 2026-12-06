# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The training frameworks a session can optimize, each as the facts a session needs of it.

A session names its framework as the component its checkout is laid out as (``--framework``): ``primus`` is Primus
running Megatron-LM, ``primus_maxtext`` Primus running MaxText on JAX. Everything else about a training session is the
same for both: the bench script contract (:mod:`hyperloom_multibranch.training`), the rule, the toolbox and the branch
protocol. What differs is what a candidate may override (the settings that define what a step trains are named
differently), which checkout paths hold the workload's definition or kernel code, how the throughput run measures,
where the code lives in a specialist's worktree, the directions a branch is dealt, and whether hipBLASLt's runtime GEMM
tuning reaches the run's GEMMs.
"""

from __future__ import annotations

from dataclasses import dataclass

#: The Primus-Turbo checkout laid beside the framework: its package (the kernels a test imports), its C++ and HIP
#: sources and its tests. Both frameworks run Turbo's kernels (its PyTorch or its JAX package).
TURBO_ROOT = "third_party/Primus-Turbo/"
TURBO_PACKAGE = TURBO_ROOT + "primus_turbo/"
TURBO_CSRC = TURBO_ROOT + "csrc/"
TURBO_TESTS = TURBO_ROOT + "tests/"
#: The aiter snapshot laid beside a Megatron checkout: aiter's Python and the C++ and CK sources it compiles its kernels
#: from.
AITER_ROOT = "third_party/aiter/"


@dataclass(frozen=True)
class TrainingBackend:
    """One training framework: ``framework``, the component name its checkout's layout and its recipes' patches go by;
    ``name``, how a specialist's prompt names it; ``pinned``, the framework settings a candidate may not override (what
    a step trains and how the run is measured); ``protected_paths``, the checkout paths that define the workload, which
    no patch may change; ``kernel_sources``, the paths whose change must bring a Primus-Turbo test (:data:`TURBO_TESTS`);
    ``pinned_envs``, the environment variables a candidate may not set: settings that change the numerics in a way a
    ten-iteration loss check cannot see but long training does; ``measures``, how a test's throughput run measures, as
    the role tells it; ``overrides_example``, framework overrides
    as a delta writes them; ``sources``, where the code a patch may change lies in a worktree; ``directions``, the
    directions a session's branches are dealt; ``gemm_tuning``, whether the bench script's ``gemm_tune`` mode tunes the
    run's GEMMs into a table a candidate replays."""

    framework: str
    name: str
    pinned: frozenset[str]
    pinned_envs: frozenset[str]
    protected_paths: tuple[str, ...]
    kernel_sources: tuple[str, ...]
    measures: str
    overrides_example: str
    sources: str
    directions: tuple[str, ...]
    gemm_tuning: bool


_MEGATRON_PINNED = frozenset(
    {
        "num_layers",
        "hidden_size",
        "ffn_hidden_size",
        "num_attention_heads",
        "num_query_groups",
        "num_experts",
        "moe_router_topk",
        "vocab_size",
        "train_iters",
        "global_batch_size",
        "seq_length",
        "max_position_embeddings",
        "lr",
        "min_lr",
        "lr_warmup_iters",
        "lr_warmup_fraction",
        "lr_decay_iters",
        "lr_decay_style",
        "weight_decay",
        "adam_beta1",
        "adam_beta2",
        "clip_grad",
        "init_method_std",
        "seed",
        "mock_data",
        "data_path",
        "train_data_path",
        "valid_data_path",
        "test_data_path",
        "tokenizer_type",
        "tokenizer_model",
        "fp8",
        "fp16",
        "bf16",
        "moe_router_force_load_balancing",
        "moe_router_load_balancing_type",
        "moe_aux_loss_coeff",
        "moe_expert_capacity_factor",
        "moe_token_drop_policy",
        "moe_pad_expert_input_to_capacity",
        "log_interval",
        "log_avg_skip_iterations",
        "log_avg_reset_interval",
        "eval_iters",
        "eval_interval",
        "exit_interval",
        "save",
        "load",
        "profile",
        "use_pytorch_profiler",
        "config",
    }
)

#: MaxText's settings for the model, the tokens and steps a step trains on (its global batch is checked as measured:
#: the per-device batch may trade against gradient accumulation), the schedule and optimizer, the data and its order,
#: the precision, the expert routing, and how the run is logged, profiled and checkpointed.
_MAXTEXT_PINNED = frozenset(
    {
        "model_name",
        "override_model_config",
        "decoder_block",
        "base_emb_dim",
        "base_num_query_heads",
        "base_num_kv_heads",
        "base_mlp_dim",
        "base_moe_mlp_dim",
        "base_num_decoder_layers",
        "head_dim",
        "num_experts",
        "num_experts_per_tok",
        "first_num_dense_layers",
        "shared_experts",
        "vocab_size",
        "mlp_activations",
        "normalization_layer_epsilon",
        "logits_via_embedding",
        "enable_dropout",
        "dropout_rate",
        "rope_type",
        "rope_max_timescale",
        "max_position_embeddings",
        "max_target_length",
        "norm_topk_prob",
        "routed_score_func",
        "routed_scaling_factor",
        "attention_type",
        "sliding_window_size",
        "use_qk_norm",
        "mlp_bias",
        "attention_bias",
        "z_loss_multiplier",
        "mtp_num_layers",
        "dtype",
        "weight_dtype",
        "grad_dtype",
        "mu_dtype",
        "quantization",
        "fp8_moe",
        "turbo_grouped_gemm_quant",
        "capacity_factor",
        "load_balance_loss_weight",
        "use_random_routing",
        "enable_rampup_batch_size",
        "steps",
        "learning_rate",
        "lr_schedule_type",
        "learning_rate_final_fraction",
        "warmup_steps_fraction",
        "learning_rate_schedule_steps",
        "wsd_decay_steps_fraction",
        "wsd_decay_style",
        "opt_type",
        "adam_b1",
        "adam_b2",
        "adam_eps",
        "adam_eps_root",
        "adam_weight_decay",
        "gradient_clipping_threshold",
        "skip_step_on_spikes",
        "init_weights_seed",
        "data_shuffle_seed",
        "enable_data_shuffling",
        "dataset_type",
        "dataset_path",
        "dataset_name",
        "train_split",
        "hf_path",
        "hf_name",
        "hf_data_dir",
        "hf_train_files",
        "grain_train_files",
        "grain_file_type",
        "train_data_columns",
        "tokenize_train_data",
        "tokenizer_path",
        "tokenizer_type",
        "add_bos",
        "add_eos",
        "packing",
        "reuse_example_batch",
        "log_period",
        "metrics_file",
        "profiler",
        "profiler_steps",
        "skip_first_n_steps_for_profiler",
        "eval_interval",
        "eval_steps",
        "enable_checkpointing",
        "load_parameters_path",
        "load_full_state_path",
        "base_output_directory",
        "run_name",
        "config",
    }
)

MEGATRON = TrainingBackend(
    framework="primus",
    name="Megatron-LM",
    pinned=_MEGATRON_PINNED,
    pinned_envs=frozenset(),
    protected_paths=("examples/", "primus/configs/"),
    kernel_sources=(TURBO_PACKAGE, TURBO_CSRC, AITER_ROOT),
    measures=(
        "Its throughput run trains the recipe as shipped for 25 iterations on synthetic data with expert load "
        "balancing forced, and reports tokens/s/GPU (the median of iterations 6 to 25), step time and peak memory"
    ),
    overrides_example="--micro_batch_size 2 --recompute_granularity full",
    sources=(
        "the framework under primus/, its launcher under runner/, Megatron-LM under third_party/Megatron-LM/, and "
        "Primus-Turbo's Python package under third_party/Primus-Turbo/primus_turbo/, which a test imports over the "
        "image's installed build, and its C++ and HIP sources under third_party/Primus-Turbo/csrc/, which a test "
        "rebuilds when they differ from the image's (once per content, kept for every later test: the first build "
        "takes about ten minutes of the test, an incremental one a few), and aiter under third_party/aiter/ (its "
        "Python, the C++ under aiter_meta/csrc/ and the CK tile headers and attention generator under "
        "aiter_meta/3rdparty/composable_kernel/ that it compiles its kernels from at run time, the CK flash-attention "
        "forward among them), which a test compiles into a JIT directory of its own when they differ (once per "
        "content: a few minutes of the test per kernel module it compiles); aiter's prebuilt assembly kernels (.co) "
        "cannot be edited, but which one runs is aiter's and Turbo's choice in Python and settings: on gfx942 the "
        "attention backward falls back from the assembly kernel to CK unless PRIMUS_TURBO_ATTN_V3_ATOMIC_FP32=1 or a "
        "routing change admits it; a compiled file itself is refused"
    ),
    directions=(
        "Memory and batch: trade activation memory for speed. Read the peak memory of your branch's tests "
        "(peak_mem_gb in test_result) against the card's: with headroom, recompute less (recompute_granularity, "
        "recompute_method, recompute_num_layers) or run a larger micro batch (micro_batch_size; the global batch is "
        "pinned, so fewer gradient-accumulation steps); without it, the reverse. Each step trades a recompute or an "
        "accumulation step against memory, so measure, do not assume.",
        "Parallel layout: the tensor, pipeline, virtual-pipeline and expert parallel sizes (tensor_model_parallel_size, "
        "pipeline_model_parallel_size, virtual_pipeline_model_parallel_size, expert_model_parallel_size, or the "
        "PRIMUS_TP, PRIMUS_PP and PRIMUS_EP environment variables the config reads) decide what each GPU computes and "
        "what crosses the network. On one node, expert parallelism over all eight GPUs moves every token twice per MoE "
        "layer; a smaller expert group, or tensor parallelism on attention, may move less. Check divisibility (layers "
        "by stages, experts by the expert group, the global batch by micro batch times data parallel) before you "
        "submit.",
        "MoE dispatch: the token dispatch and combine around the experts and the grouped GEMM inside them. Read how this "
        "recipe dispatches (Primus-Turbo DeepEP, its CU count, the sync-free MoE stages, the permute fusion, the grouped "
        "GEMM backend) in the config and in primus/backends/megatron, and change the one the evidence names: a dispatch "
        "that synchronizes the host, pads to a capacity, or launches one GEMM per expert.",
        "Fusions: kernels the step launches that a fused path removes: rotary embedding, cross-entropy, RMSNorm with the "
        "following linear, the router with its auxiliary score, the permute and unpermute around the experts, the "
        "gradient accumulation into the weight's gradient. Find which fused path the config leaves off or which falls "
        "back silently (a shape or dtype the fused kernel does not take), and turn it on or make it apply.",
        "Communication overlap: the gradient reduce-scatter and parameter all-gather of the distributed optimizer, and "
        "the expert all-to-all, overlapped with compute or not (overlap_grad_reduce, overlap_param_gather, "
        "ddp_num_buckets, ddp_average_in_collective, overlap_moe_expert_parallel_comm) and the RCCL settings they run "
        "with. A bucket size or count that leaves the last reduce exposed, or a collective on the compute stream, costs "
        "time every step.",
        "Kernels and backends: the attention, GEMM, normalization and activation kernels the step runs: Primus-Turbo or "
        "Transformer Engine, hipBLASLt or the Triton path. Read which one each module calls in primus/backends/megatron, "
        "third_party/Megatron-LM and third_party/Primus-Turbo/primus_turbo (pytorch/ops picks the backend; triton/ and "
        "flydsl/ hold Turbo's own kernels), then switch to the faster one, change the dispatch where it picks a slow "
        "path for this model's shapes (head size, experts, sequence length), or change a Turbo Python, Triton or FlyDSL "
        "kernel itself (its tiling, warps, stages, autotune configurations, the work it fuses). The profile's operators "
        "table says which: an operator well below its roofline at these shapes, with a large share of the step, is the "
        "target. A Turbo change brings its own test at this recipe's shapes, which kernel_check runs and times against "
        "the parent before you submit; gpu_run runs your own microbenchmark or profiler on an idle card; gemm_tune "
        "tunes the hipBLASLt GEMMs (most of the step's GPU time) into a table a candidate replays.",
        "Host and runtime: what the host does around the GPU work each step: the allocator (PYTORCH_HIP_ALLOC_CONF "
        "expandable segments), a host synchronization in the step (.item(), .cpu(), a boolean mask), logging or "
        "timing that waits on the GPU every iteration, the data loader, garbage collection. A step whose time is not "
        "its kernels' sum has host work to remove.",
    ),
    gemm_tuning=True,
)

MAXTEXT = TrainingBackend(
    framework="primus_maxtext",
    name="MaxText (JAX)",
    pinned=_MAXTEXT_PINNED,
    # 0 accumulates the attention backward's dQ with bf16 atomics (about 1.7x faster than the fp32-atomic kernel the
    # image selects): ten steps of loss stay on the baseline's, but real-data training spikes and diverges (DeepSeek-V2
    # 16B on MI355X: 90 gradient-norm spikes in 2,700 steps against 27, and a NaN at step 641 in another recipe).
    pinned_envs=frozenset({"NVTE_CK_IS_V3_ATOMIC_FP32"}),
    # MaxText's own configurations: its defaults (base.yml) and the model files a recipe's model_name selects.
    protected_paths=("examples/", "primus/configs/", "third_party/maxtext/src/maxtext/configs/"),
    kernel_sources=(TURBO_PACKAGE, TURBO_CSRC),
    measures=(
        "Its throughput run trains the recipe as shipped for 30 steps on synthetic data, and reports tokens/s/GPU (the "
        "median of steps 11 to 30: XLA compiles the step in the first, and the next few settle), step time and peak "
        "memory (XLA's estimate of the compiled step's). The global batch, per_device_batch_size times "
        "gradient_accumulation_steps times the GPUs, is what a step trains: a candidate whose run trains another is "
        "refused (global_batch_changed), so a smaller per-device batch comes with as many more accumulation steps. "
        "The loss check starts from the weights MaxText initializes, and how it draws them depends on how the layers "
        "are stacked: with scan_layers false each layer draws its own from the parent's random stream "
        "(layers/nnx_decoders.py), so unless the unscanned layers draw theirs as the scanned stack does, the run trains "
        "other weights from iteration 1 and fails the loss check as a different seed does"
    ),
    overrides_example="--remat_policy full --per_device_batch_size 7 --gradient_accumulation_steps 2",
    sources=(
        "the framework under primus/ (primus/backends/maxtext holds its MaxText adapter, the environment it sets, "
        "env_spec.py with the XLA flags it manages, its patches over MaxText, and its kernel bindings), its launcher "
        "under runner/, MaxText under third_party/maxtext/src/maxtext/ (layers/ holds the model's modules: moe.py the "
        "experts' dispatch and GEMMs, attentions.py the attention, its kernels/; trainers/pre_train/train.py the step), "
        "which a test runs in place of the image's, and Primus-Turbo's Python package under "
        "third_party/Primus-Turbo/primus_turbo/ (jax/ holds its JAX operators, flydsl/ and triton/ its kernels), which "
        "a test imports over the image's installed build, and its C++ and HIP sources under "
        "third_party/Primus-Turbo/csrc/, which a test rebuilds for JAX when they differ from the image's (once per "
        "content, kept for every later test: the first build takes about fifteen minutes of the test). JAX, XLA and "
        "Transformer Engine are compiled into the image: the XLA compiler is reached through XLA_FLAGS (which Primus "
        "appends its managed flags to, and the recipe's XLA_FLAGS_APPEND after them: a flag set there changes only "
        "through a patch to primus/backends/maxtext) and Transformer Engine's attention through its NVTE_ settings; a "
        "compiled file itself is refused"
    ),
    directions=(
        "Memory and batch: trade activation memory for speed. Read the peak memory of your branch's tests "
        "(peak_mem_gb in test_result, XLA's estimate) against the card's: with headroom, rematerialize less "
        "(remat_policy: minimal, save_dot_with_context_except_mlp, save_qkv_proj, full, or custom with each named "
        "tensor of the layer, decoder_layer_input, context, mlpwi_0, mlpwo, moe_mlpwi_0 and the rest, set to device, "
        "offload or remat) or run a larger per-device batch with fewer accumulation steps (the global batch is checked, "
        "so per_device_batch_size and gradient_accumulation_steps move together); without it, the reverse. "
        "XLA_PYTHON_CLIENT_MEM_FRACTION is how much of the card JAX may take. Measure, do not assume.",
        "Parallel layout: the device mesh (ici_fsdp_parallelism, ici_expert_parallelism, ici_tensor_parallelism, "
        "ici_data_parallelism, ici_sequence_parallelism and ici_context_parallelism, whose product is the node's GPUs, "
        "-1 taking the rest) decides what each GPU computes and what crosses the network: FSDP all-gathers every "
        "weight and reduce-scatters every gradient each step, expert parallelism moves the tokens to their experts. "
        "Read the recipe's mesh, the MoE sharding settings (shard_exp_on_fsdp, moe_dispatch_no_expert_sharding) and "
        "how MaxText shards each axis (logical_axis_rules), and check the peak memory of a layout before you submit.",
        "MoE dispatch: how the tokens reach their experts and the expert GEMMs run: dense dispatch to a capacity "
        "(sparse_matmul false; the capacity_factor is pinned), or sorted tokens through a grouped GEMM (sparse_matmul "
        "true, megablox, use_turbo_grouped_gemm with turbo_grouped_gemm_backend hipblaslt or flydsl), ring-of-experts "
        "(use_ring_of_experts), chunking (num_moe_token_chunks) and Primus-Turbo's DeepEP dispatch "
        "(use_turbo_deepep_dispatch). Read the recipe's choice in the config and in third_party/maxtext layers/moe.py "
        "and primus/backends/maxtext, and change the one the evidence names.",
        "XLA compilation and scheduling: what the compiler makes of the step: the latency-hiding scheduler, fusion, "
        "command buffers, the GEMM autotuner (XLA_GPU_AUTOTUNE_LEVEL picks the level Primus passes; the recipe's env: "
        "block wins over a candidate's), dynamic slice fusion, the scan over layers (scan_layers) and how the layer "
        "stack is laid out. XLA_FLAGS adds flags before Primus's managed ones; the step's HLO "
        "(--xla_dump_to through gpu_run) says what the compiler did. A flag that changes what is computed (a lower "
        "precision, an approximate op) must still pass the loss check.",
        "Communication overlap: the FSDP all-gathers and reduce-scatters, the gradient all-reduce and the expert "
        "collectives, overlapped with compute or not: XLA's combine thresholds "
        "(--xla_gpu_all_gather_combine_threshold_bytes, --xla_gpu_reduce_scatter_combine_threshold_bytes), pipelined "
        "collectives (--xla_gpu_enable_pipelined_all_gather and its siblings), the stream priorities "
        "(DEBUG_HIP_IGNORE_STREAM_PRIORITY, GPU_MAX_HW_QUEUES) and the RCCL settings. The profile's communication "
        "share and the gap between a step's time and its kernels' say how much is exposed.",
        "Kernels and backends: the attention, GEMM, normalization and activation kernels the step runs: Transformer "
        "Engine's fused attention (CK through the NVTE_ settings, attention in the config), XLA's hipBLASLt GEMMs (its "
        "autotuner picks their kernels), and Primus-Turbo's JAX operators (third_party/Primus-Turbo/primus_turbo/jax, "
        "with flydsl/ and triton/ kernels: the grouped GEMM among them). The profile's operators table says which: an "
        "operator well below its roofline at these shapes, with a large share of the step, is the target. Switch to the "
        "faster backend, change the dispatch where it picks a slow path for this model's shapes, or change a Turbo "
        "Python, FlyDSL or Triton kernel itself (its tiling, warps, stages, the work it fuses). A Turbo change brings "
        "its own test at this recipe's shapes under third_party/Primus-Turbo/tests/jax, which kernel_check runs and "
        "times against the parent before you submit; gpu_run runs your own microbenchmark or profiler on an idle card.",
        "Host and runtime: what the host does around the GPU work each step: the data pipeline, a host synchronization "
        "in the step, JAX's dispatch of the compiled step, the allocator (XLA_PYTHON_CLIENT_ALLOCATOR, "
        "XLA_PYTHON_CLIENT_MEM_FRACTION) and the HIP and HSA settings Primus exports (primus/backends/maxtext/"
        "env_spec.py). A step whose time is not its kernels' sum has host work or idle gaps to remove.",
    ),
    gemm_tuning=False,
)

#: The training frameworks, by the component name a session's ``--framework`` gives.
TRAINING_BACKENDS = {backend.framework: backend for backend in (MEGATRON, MAXTEXT)}


def training_backend(framework: str) -> TrainingBackend:
    """The backend a training session of ``framework`` runs; raises ``ValueError`` for one no backend runs."""

    try:
        return TRAINING_BACKENDS[framework]
    except KeyError:
        raise ValueError(
            f"no training backend runs the framework {framework!r}: one of {', '.join(sorted(TRAINING_BACKENDS))}"
        ) from None


__all__ = [
    "AITER_ROOT",
    "MAXTEXT",
    "MEGATRON",
    "TRAINING_BACKENDS",
    "TURBO_CSRC",
    "TURBO_PACKAGE",
    "TURBO_ROOT",
    "TURBO_TESTS",
    "TrainingBackend",
    "training_backend",
]
