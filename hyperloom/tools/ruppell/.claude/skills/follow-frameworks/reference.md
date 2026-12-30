# What ruppell's framework adapters depend on in vLLM and SGLang (reference)

The inventory behind [SKILL.md](SKILL.md), taken from the code. Nothing was run on a GPU. ruppell's line numbers
drift as the code changes: recheck a row before relying on it, and update the table when an adapter changes.

## What was checked

| Tree | Version | Where |
| --- | --- | --- |
| ruppell | this repository, when the inventory was taken | |
| vLLM, the version last traced ("the pin" below) | a development build | its line numbers are in the "Pin" columns; on a public release, use the main columns or recheck |
| vLLM upstream | `main` `463e23b` (2026-11-05), `v0.33.0rc3` (2026-11-02), `v0.32.0` | raw files from GitHub |
| SGLang, the pin | `v0.5.22` (`baa9bef`) | a local checkout |
| SGLang upstream | `v0.5.23` (released 2026-11-02, newer than the pin) and `main` `3fa242f` (2026-11-05) | raw files from GitHub |
| TraceLens | `origin/main` `054c15a` (2026-11-04) | a clone, `git show origin/main:<file>` |
| PyTorch, Triton, AITER (used by `tuning.py` and the collectives) | `main` on GitHub, 2026-11-05 (AITER `d0fd39399b`) | `gh api`; the versions inside the images were not checked |

**How to read the tables.**
- **Paths:** ruppell paths are relative to `python/ruppell/`, unless they start with `tests/`, `docs/` or `.claude/`.
  Framework paths are relative to the package root (`vllm/...`, `python/sglang/srt/...` written as `srt/...`).
- **"main ok":** the symbol exists on upstream `main`, and on `v0.33.0rc3`/`v0.32.0` (vLLM) or `v0.5.23` (SGLang),
  with the same leading parameters, unless the row says otherwise.
- **"unverified":** read from code only, or not checked at all, as the row says.

## Summary counts

Each count is the number of rows in the matching table below. A row is one framework symbol, attribute, environment
variable or entry point the code depends on.

| Adapter | Touchpoints | Of which silent when they break |
| --- | --- | --- |
| vLLM core (`adapters/vllm/__init__.py`) | 36 | 12 (#2, 3, 6, 10-13, 18, 23, 29, 32, 34) |
| vLLM compiled path (`adapters/vllm/compiled.py` + `adapters/inductor/program.py`) | 26 | 24 (all but #41, 54) |
| vLLM collectives (`adapters/vllm/collectives.py`, `TARGETS`) | 33 | 33 |
| SGLang (`adapters/sglang/__init__.py`, `launch.py`) | 49 | 17 (#3-5, 13, 20, 22, 24-26, 28, 29, 33, 34, 37, 40, 41, 49) |
| SGLang collectives (`SGLANG_TARGETS`) | 17 | 17 |
| Shared torch / Triton (`tuning.py`, graph keys, capture counting, `torch.distributed`) | 17 | 7 (C #4-6, 12, 14, 15, 17) |

**No code decides by a vLLM or SGLang version.** A traced process records the version of the framework it
has imported (`versions.loaded()`, in the process's context as `platform_loaded.frameworks`), so a run says
what it was recorded on; nothing reads it back to decide.
- There is no `vllm.__version__` check and no SGLang version check anywhere in `python/ruppell`.
- "Pinned to v0.5.22" appears only in docstrings and docs: `adapters/sglang/__init__.py:2-3` and
  `adapters/vllm/collectives.py:91`.
- The only version-gated decision is ROCm's: the registry's entry `sglang_graph_packet_capture` in
  `workarounds.py`, and `adapters/sglang/launch.py:18`.
- The adapters' only protection is checking the **signatures** of the methods they wrap.

---

## Part A. The vLLM adapter

### A.1 Entry point and installation

| # | Dependency | ruppell | Framework (pin) | Notes |
| --- | --- | --- | --- | --- |
| 1 | entry-point group `vllm.general_plugins` → `ruppell.adapters.vllm:register` | `pyproject.toml:22-23`; `cli.py:240-241` (`PLUGINS`); `cli.py:244-258` (`--plugins` writes a bare dist-info) | `vllm/plugins/__init__.py:18` (`DEFAULT_PLUGINS_GROUP`), `:77-90` (`load_general_plugins`) | **`func()` is called unguarded** (`:89-90`), so an exception in `register()` kills every vLLM process. A failure to *import* the plugin is caught and logged (`:70-71`). main ok |
| 2 | `VLLM_PLUGINS` (env) | not read | `vllm/envs.py:115`, `:1157`; filter at `plugins/__init__.py:40,64` | When set, it must list `ruppell`, or the plugin silently never loads |

`register()` (`adapters/vllm/__init__.py:630-663`):
- **The switch:** a no-op unless `RUPPELL_VLLM=1` (`:637`).
- **What it adds:** the tuning patches (`:640-643`), the collectives (`:644-649`) and the compiled-path patches
  (`:650-654`).
- **How modules get patched:** `PATCHES` names the modules (`:627`). Modules already imported are patched at once;
  the rest are patched by a `sys.meta_path` finder (`_PostImport`, `:597-624`) that wraps `loader.exec_module`.

### A.2 Classes, methods and functions wrapped or called (vLLM core)

The signature check (`EXPECTED` `:342-350`, `check_signatures` `:353-364`) compares only the **leading parameter
names**.

| # | Framework symbol | ruppell | Pin | main / 0.33rc3 / 0.32 | On mismatch |
| --- | --- | --- | --- | --- | --- |
| 3 | module `vllm.v1.worker.gpu.model_runner` (`TARGET`) | `__init__.py:75`, `:627` | exists | main ok | **Silent.** If the module is never imported (the mm-encoder runner), nothing is patched and nothing is logged; `ruppell.init` never runs, so the process is untraced. The V1 runner `vllm.v1.worker.gpu_model_runner` (`V1_RUNNER`), where it is made, logs "NOT active" |
| 4 | `GPUModelRunner.load_model(self, ...)` | `:343`, `:420-458` | `model_runner.py:387` | main `:390` adds kw `model=`; ok | refuse (logs "NOT active") |
| 5 | `GPUModelRunner.profile_run(self)` | `:344`, `:527` | `:912` | main `:1074` adds `randomize_inputs` (passed through); ok | refuse |
| 6 | `GPUModelRunner.capture_model(self, *, profile_only=False)` | `:347`, `:460-479`; reads kwarg `profile_only` `:469` | `:962` | main `:1145` ok | refuse; if `profile_only` is renamed, the profiling capture is silently named `capture_model` |
| 7 | `GPUModelRunner.execute_model(self, scheduler_output, intermediate_tensors, dummy_run, ...)` | `:348`, `:481-505`; reads `dummy_run` as kwarg or `args[1]` `:482` | `:1595` | main `:1824` ok | refuse. **Semantics not checked:** the step closes when `execute_model` returns non-None or when `sample_tokens` returns (`:503-512`) |
| 8 | `GPUModelRunner.sample_tokens(self, grammar_output)` | `:349`, `:507-512` | `:1953` | main `:2215` ok | refuse |
| 9 | `GPUModelRunner.initialize_kv_cache(self, kv_cache_config, ...)` | `:530-537` | `:562` | main `:644` adds `extensible`; ok | logs; the KV zero-fill stays unscoped |
| 10 | `GPUModelRunner.shutdown(self)` | `:418`, `:514-526` | `:2185` | main `:2470` | optional: without it, no flush at shutdown (silent) |
| 11 | `runner.cudagraph_manager.capture` (`ModelCudaGraphManager.capture`) | `:463-465` (role `target`) | attr `:696`, method `cudagraph_utils.py:527` | main `:801`, `cudagraph_utils.py:662` | **Silent**: graph keys get role `other` |
| 12 | `runner.speculator.capture` | `:466-468` (role `drafter`) | `spec_decode/speculator.py:58`; attr `model_runner.py:273/278` | main `speculator.py:89` | silent (role `other`) |
| 13 | `runner.speculator.propose` (scope `drafter.propose`) | `:442-444` | `speculator.py:62` | main `:93` | silent (drafter eager work is charged to `runner.sample_tokens`) |
| 14 | `vllm.compilation.breakable_cudagraph.BreakableCUDAGraphCapture.add_eager(self, fn)` | `:367-400` (exact params `['self','fn']` `:376`) | `breakable_cudagraph.py:127`, `:197` | main `:135`, `:205` | logs "eager breaks will not be scoped" |
| 15 | `BreakableCUDAGraphCapture._num_eager_breaks` (attr) | `:387` | `:156` | main `:164` | AttributeError at capture (unguarded) |
| 16 | `vllm.v1.worker.gpu.warmup._warmup_kernels` or `warmup_kernels(model_runner, worker_execute_model, worker_sample_tokens)` | `:545-563`, `:76` | `warmup.py:213`, `:243` | main `:370`, `:414` | logs; warmup is then named only through #17 |
| 17 | `vllm.v1.worker.gpu_worker.Worker.compile_or_warm_up_model` (wrapped whole as warmup) | `:582-592`, `:77` | `gpu_worker.py:762`. It runs `kernel_warmup` `:796`, `warmup_kernels` `:800` and `capture_model` `:804` | main `:1079`, which also runs `run_kv_cache_sizing_warmup` `:1147`; all inside, ok | logs; **startup steps then count as engine steps** (a half-trace) |
| 18 | `vllm.distributed.get_tensor_model_parallel_rank()` | `:316-318` | `distributed/parallel_state.py:2267` | | silent fallback to rank 0 |
| 19 | `torch.cuda.CUDAGraph.capture_begin` (graph keys `role\|passN\|gM`) | `:124-145` | torch | | none (torch API) |

### A.3 Attributes and fields read (vLLM core)

| # | Field | ruppell | Pin | main |
| --- | --- | --- | --- | --- |
| 20 | `SchedulerOutput.num_scheduled_tokens` (dict) | `step_fields` `:92` | `v1/core/sched/output.py:237` | `:250` |
| 21 | `SchedulerOutput.scheduled_spec_decode_tokens` (dict of lists) | `:93` | `:244` | `:257` |
| 22 | `SchedulerOutput.scheduled_new_reqs[].req_id`, `.num_computed_tokens` | `:95-96` | `:229`; `NewRequestData` `:37-44` | `:242` |
| 23 | `SchedulerOutput.scheduled_cached_reqs.req_ids`, `.num_computed_tokens` (read with `getattr` defaults: **silent** if renamed) | `:97-99` | `CachedRequestData` `:131-144` | `:144-157` |
| 24 | `SchedulerOutput.total_num_scheduled_tokens` | `:114` | `:240` | `:253` |
| 25 | `runner.vllm_config` | `:314`, `:453` | | |
| 26 | `vllm_config.model_config.model` | `:323` | `config/model.py:127` | |
| 27 | `vllm_config.parallel_config.tensor_parallel_size` | `:324` | `config/parallel.py:124` | |
| 28 | `vllm_config.compilation_config.cudagraph_mode` | `:327` | `config/compilation.py:614` | |
| 29 | `vllm_config.speculative_config` `.method`, `.num_speculative_tokens` (`getattr`) | `:321`, `:329-330` | `config/speculative.py:381`, `:387` | |
| 30 | `vllm_config.shutdown_timeout` (warns when 0) | `:453-457` | `config/vllm.py:449` (default 0) | `:482` |
| 31 | `runner.model` (hooked as `model.*`) | `:439` | `model_runner.py:399` | |
| 32 | `runner.speculator.model` (hooked as `drafter.*`) | `:440-441` | `speculator.py:190` | main `:271` |

What `step_fields` derives (`:90-119`):
- **Per request:** context length = computed + scheduled.
- **The kind:**
  - decode: every request has `scheduled == 1 + len(spec tokens)`;
  - prefill: none does;
  - mixed: some do;
  - empty: no requests.
- **The fingerprint:** a blake2b of `[req_id, scheduled, spec]`, sorted by request id.
- **The definition differs from vLLM's** context/generation split (Part G.1).

### A.4 Environment and configuration (vLLM core)

| # | Variable | ruppell | Effect |
| --- | --- | --- | --- |
| 33 | `VLLM_USE_BREAKABLE_CUDAGRAPH` (read only, recorded as a run field) | `:328` | Module hooks run inside breakable graphs. The pin defines it at `envs.py:178`, `:770` |
| 34 | `VLLM_USE_V2_MODEL_RUNNER` (not read) | — | **Decides whether the adapter can work at all.** The pin defaults ROCm `DeepseekV32/V4/GlmMoeDsa` to the V1 runner (`config/vllm.py:73-75`, `:690-698`), and also falls back to V1 without Triton or with unsupported features (`:700-713`). main has no ROCm V1 list; V2 is the default unless unsupported. Under V1 the adapter is silently inactive (#3) |
| 35 | `RUPPELL_VLLM`, `RUPPELL_VLLM_HOOKS`, `RUPPELL_DETAIL`, `RUPPELL_DETAIL_KINDS` (ruppell's own) | `:637`, `:438`, `:222`, `:241` | |
| 36 | process model (worker processes import the runner; the API server and engine core do not) | `_PostImport` `:597-624` | |

### A.5 The compiled path (`adapters/vllm/compiled.py`, `adapters/inductor/program.py`)

Every patch here is `getattr(...) is None → return`, with no log, unless the row says otherwise. When one breaks, kernels
keep the scope `model` or `compiled.piece`, which only the granularity check catches (Part D).

| # | Framework symbol / format | ruppell | Pin | main |
| --- | --- | --- | --- | --- |
| 38 | module `vllm.compilation.piecewise_backend` (`PIECES`) | `compiled.py:47` | exists | ok |
| 39 | `PiecewiseBackend.__call__(self, *args)` | `:340-363` | `piecewise_backend.py:358` | `:357` |
| 40 | `PiecewiseBackend.piecewise_compile_index` | `:307-308` | `:125` | `:124` |
| 41 | `PiecewiseBackend.graph` (the piece's FX graph; `None` on a compile-cache hit) | `:255-259` (logs) | `:122` | `:121` |
| 42 | module `vllm.compilation.backends` (`BACKENDS`) | `:48` | exists | ok |
| 43 | `VllmBackend.__call__(self, graph, example_inputs)` | `:373-392` (a failure inside logs) | `backends.py:1020` | `:1048` |
| 44 | `VllmBackend.split_gm`, `.piecewise_graphs[]` (`SplitItem.is_splitting_graph`, `.submod_name`), `split_gm._modules` | `:456-484` | `:823-824`, `:408-410` | `:846-847`, `:433-435` |
| 45 | module `vllm.compilation.codegen` (`CODEGEN`) | `:49` | exists | ok |
| 46 | `codegen.compile_execution_fn(execution_code, submod_callables, submod_names, ...)`, **also patched in `backends`' namespace** (imported by name, `backends.py:27`) | `:395-416` | `codegen.py:165` | `:166` |
| 47 | generated global names `__vllm_inlined_submods__<i>`; the returned fn's `.func`/`__globals__` | `:419-434` | `codegen.py:79` | `:79` |
| 48 | modules `vllm.model_executor.layers.attention.attention` and `vllm.attention.layer` (`ATTENTION`) | `:51`, `:534-535` | only the first exists | the second is missing on main/0.33rc3/0.32 (harmless) |
| 49 | `get_attention_context(layer_name)`, returning a tuple whose `[1]` is the layer | `:487-505` (logs per layer) | `attention.py:673` | `:715` |
| 50 | the same function re-bound in every `vllm*` module that imported it by name | `:503-505` | importers: `compilation/passes/fusion/mla_rope_kvcache_cat_fusion.py:10`, `models/deepseek_v32/attention.py:15`, `attention/kv_transfer_utils.py:23` | |
| 51 | attention layer `.impl`, `.layer_name`; `impl.forward`, `impl.do_kv_cache_update` | `:508-527` | | unverified per backend |
| 52 | FX nodes: `.op`, `.name`, `.target`, `.meta["nn_module_stack"]` | `:242-250` | torch.fx | |
| 53 | module `torch._inductor.codecache`; `PyCodeCache.load_by_key_path` (a classmethod) | `:50`, `:313-337` | torch main `codecache.py:5124`, `:5155` | |
| 54 | `torch._inductor.config.trace.provenance_tracking_level` (set to ≥ 1) | `:316-320` (logs on failure) | torch main `config.py:3354` | |
| 55 | Inductor program format: `# Topologically Sorted Source Nodes: [...], Original ATen: [...]` (or `Unsorted`) before each launch | `inductor/program.py:41` | torch | **highest risk**: a reworded comment means zero sites |
| 56 | `# [Provenance debug handles] <h>` within 2 lines after it | `program.py:42`, `:79-84` | torch | |
| 57 | program entry `Runner.call` (torch 2.13) or module-level `call`, and a module `runner` | `program.py:54-64`; `compiled.py:99-105` | torch | |
| 58 | launch-line forms `k.run(`, `extern_kernels.x(`, `torch.ops.a.b(`, and the `triton_(poi\|red\|per\|tem\|for\|mm\|bmm\|fused)_` prefix | `program.py:45-47` | torch | used by the Inductor join; the vLLM path uses only sites |
| 59 | vLLM IR op names in a site's handle (`torch.ops.vllm.moe_forward.default:4`), matched to FX node names | `compiled.py:175-184`, `:216-227` | | |
| 60 | `VLLM_DISABLE_COMPILE_CACHE` (**set** to 1 unless already set) | `:532` | `envs.py:158`, `:375`, `:1399` | `:1503` |
| 61 | `TRITON_CACHE_DIR` (**set** where Inductor would set it) via `torch._inductor.runtime.cache_dir_utils.triton_cache_dir(device)` | `program.py:159-177` | torch main `cache_dir_utils.py:37` | |
| 62 | `RUPPELL_VLLM_COMPILED` (ruppell's) | `:65-66` | | |
| 63 | compile-cache semantics: a hit loads no FX graph (#41), hence #60 | `:255-259` | | |

### A.6 Collectives (`adapters/vllm/collectives.py`)

**`TARGETS`** (`:79-90`) is `{module: {class or "*": (backend, [methods])}}`. `patch_module` (`:359-374`) silently skips
a missing class or method. The list of what was wrapped (`_wrapped`, `:119`, `:374`, `:387`) is **never logged or
written**, so a renamed communicator loses its collective marks with no message.

| # | Target (vLLM) | Methods | Pin | main |
| --- | --- | --- | --- | --- |
| 64-72 | `device_communicators.cuda_communicator.CudaCommunicator` | `all_gather`, `all_gatherv`, `reduce_scatter`, `reduce_scatterv`, `send`, `recv`, `broadcast`, `dispatch`, `combine` (9) | `:53`; methods at `:464`, `:774`, `:500`, `:527`, `:663`, `:675`, `:691`, `:917`, `:941` | all present (class `:35`) |
| 73 | `custom_all_reduce.CustomAllreduce.all_reduce` (`custom_all_reduce` deliberately not wrapped, `:24-27`) | 1 | `:107`, `:422` (`custom_all_reduce` calls `self.all_reduce`, `:441-457`) | `:117`, `:517` |
| 74-75 | `aiter_custom_all_reduce` `"*"` (every class defined there) | `custom_all_reduce`, `all_reduce` | `AiterCustomAllreduce` `:19`, `custom_all_reduce` `:56`; **`all_reduce` not defined there (skipped)** | `:73` |
| 76 | `quick_all_reduce.QuickAllReduce.quick_all_reduce` | 1 | `:44`, `:339` | `:46`, `:372` |
| 77 | `symm_mem.SymmMemCommunicator.all_reduce` | 1 | `:25`, `:127` | ok |
| 78 | `flashinfer_all_reduce` `"*"` `.all_reduce` | 1 | `FlashInferAllReduce` `:352`, `:474` | `:415`, `:551` |
| 79-86 | `pynccl.PyNcclCommunicator` | `all_reduce`, `all_gather`, `all_gatherv`, `reduce_scatter`, `reduce_scatterv`, `send`, `recv`, `broadcast` (8) | `:63` | `:91` |
| 87 | the input tensor found by parameter name (`INPUT_NAMES` `:113`: `input_tensor`, `in_tensor`, `input_`, `input`, `inp`, `tensor`, `hidden_states`); falls back to the first tensor | `_input_arg` `:230-240` | | |
| 88 | communicator `.world_size`, `.rank_in_group` or `.rank` | `_group` `:172-192` | | |
| 89-96 | `torch.distributed` `all_reduce`, `all_gather_into_tensor`, `reduce_scatter_tensor`, `all_gather`, `broadcast`, `send`, `recv` (`TORCH_DIST` `:106`; `get_world_size`/`get_rank(group)` `:188-189`) | `:377-387` | torch | |

**Not covered at the pin** (verified by reading `cuda_communicator.py`):
- **`device_communicators/flashinfer_pcie_ipc_all_reduce.py`, `FlashInferPcieIpcAllReduce.all_reduce` (`:41`, `:171`).**
  It is dispatched at `cuda_communicator.py:383-385`, but `CudaCommunicator.all_reduce` itself is not wrapped.
- **AITER's fused all-reduce + RMSNorm.** `vllm/_aiter_ops.py:998-1010` calls `aiter_ar.aiter_ca.custom_fused_ar_rms`
  directly, past every wrapper. The AllReduce-RMS fusion passes (`compilation/passes/fusion/allreduce_rms_fusion.py:1168`)
  and `minimax_rms_norm/rms_norm_tp.py:246` (`custom_fused_qknorm_ar`) do the same.
- **What those kernels still get:** only the name-based recognition in `limits.py:21-27`.
- **AITER's own `CustomAllreduce` is wrapped only for SGLang.** `aiter.dist...custom_all_reduce` appears in
  `SGLANG_TARGETS`, not in `TARGETS`; for vLLM, `AiterCustomAllreduce.custom_all_reduce` (#74) covers the plain path.

### A.7 What happens on an unsupported vLLM

| Case | Behaviour |
| --- | --- |
| Signatures of #4-8 differ | Logs `vllm adapter NOT active in this process; hooks do not match the runner: ...` and leaves the process untraced (`__init__.py:409-412`). `tests/test_adapter_offline.py` tests this |
| V1 runner, or the runner module moved | **Silent**: nothing is patched, nothing is logged, and no run records come from workers (#3) |
| `initialize_kv_cache`, `add_eager`, warmup or `Worker.compile_or_warm_up_model` missing or changed | Logged, traced partially (`:413-415`, `:536`, `:556-561`, `:589`). The last one turns startup steps into engine steps |
| Compiled-path internals changed | Silent, apart from a per-program or per-layer log on an exception (`compiled.py:331-333`, `:387-388`, `:411-412`, `:496-497`). After capture, a summary line appears only when at least one program was rewritten (`__init__.py:471-478`) |
| Collective targets renamed | Silent |
| `RUPPELL_VLLM=1` without a runtime | `ruppell.init` refuses, so the worker fails at load, unless `RUPPELL_FAIL_OPEN=1`, which makes it untraced with one message (`tests/test_fail_safe_offline.py`) |
| An exception in `register()` itself | vLLM does not catch it (`plugins/__init__.py:89-90`): the server dies |

---

## Part B. The SGLang adapter (`adapters/sglang/__init__.py`, `launch.py`)

### B.1 Entry point and installation

| # | Dependency | ruppell | SGLang v0.5.22 | Notes |
| --- | --- | --- | --- | --- |
| 1 | entry-point group `sglang.srt.plugins` → `ruppell.adapters.sglang:register` | `pyproject.toml:25-26`; `cli.py:240-241` | `srt/plugins/__init__.py:29`, `:103` | Both loading and calling are guarded (`:84`, `:136`): a failing plugin is logged and SGLang runs untraced. main and v0.5.23 ok |
| 2 | the processes that call `load_plugins()`: the scheduler (`run_scheduler_process`, `managers/scheduler.py:6089`), the detokenizer (`detokenizer_manager.py:546`), the DP controller (`data_parallel_controller.py:882`), the engine (`entrypoints/engine.py:281`, `:1151`), `launch_server.py:79`, `cli/serve.py:197` | `__init__.py:5-9` | | |
| 3 | `SGLANG_PLUGINS` (env whitelist) | not read | `plugins/__init__.py:53` | When set, it must include `ruppell` |
| 4 | `SGLANG_PLATFORM` (excludes dists of other platforms) | not read | `:89-101` | Irrelevant unless ruppell were a platform dist |

**`register()`** (`:760-779`):
- **The switch:** a no-op unless `RUPPELL_SGLANG=1`.
- **What it adds:** the collectives (`:765-770`).
- **What it patches:**
  - `sglang.srt.managers.scheduler`;
  - `sglang.srt.entrypoints.http_server` (`PATCHES` `:757`), at once if imported, otherwise through `_PostImport`
    (`:728-754`).
- **The model side** is patched lazily inside `Scheduler.init_model_worker` (`:607-612`).
- **Not used:** the tuning pin (`tuning.py`) and the compiled-path scopes are never installed for SGLang. See Part F.
- **SGLang's own `HookRegistry`** (`plugins/__init__.py:15-19`, applied after plugins) is not used; ruppell
  monkeypatches.

### B.2 Classes, methods and functions wrapped or called

The signature check is `_check` (`:463-475`), against `SCHEDULER_EXPECTED` (`:568-576`) and `RUNNER_EXPECTED`
(`:478-483`). It goes through `inspect.signature`, which follows `functools.wraps`; several of these methods carry
SGLang's `@scheduler_stage_method` decorator.

| # | SGLang symbol | ruppell | v0.5.22 | v0.5.23 / main | On mismatch |
| --- | --- | --- | --- | --- | --- |
| 5 | module `sglang.srt.managers.scheduler` | `:86` | exists | ok | patch skipped silently if `Scheduler` is missing (`:598-600`) |
| 6 | `Scheduler.init_model_worker(self)` | `:569`, `:607-612` | `scheduler.py:1098` | ok | refuse ("sglang adapter NOT active") |
| 7 | `Scheduler.get_next_batch_to_run(self, running_batch, last_batch)` (decorated) | `:570`, `:614-631` | `:3766` (now returns `NextBatchPlan`, not read) | ok | refuse |
| 8 | `Scheduler.run_batch(self, batch, ...)` (decorated; SGLang's own `scheduler.run_batch` span) | `:571`, `:633-653` | `:4489-4490` | ok | refuse |
| 9 | `Scheduler.process_batch_result(self, batch, result)` | `:572`, `:659-661` | `:4921` | ok | refuse |
| 10 | `Scheduler.launch_batch_sample_if_needed(self, batch_result, cur_batch)` | `patch_scheduler` | `:4883` | gone after v1.0.0: sampling is part of `run_batch` | wrapped only where it exists |
| 11 | `Scheduler.on_idle(self)` (decorated) | `:574`, `:663-665` | `:5072` | ok | refuse |
| 12 | `Scheduler.release_host_resources(self)` (graceful-exit flush) | `:575`, `:667-669` | `:1876` | ok | refuse |
| 13 | overlap loop order: `process_batch_result(N-1)` → `get_next_batch_to_run` → `run_batch` → `on_idle` → `launch_batch_sample_if_needed` | step-open logic `:614-665` | `event_loop_overlap` `:1975` | main `:2153-2209`, same order | **Not checked**: a reordering silently moves step boundaries |
| 14 | module `sglang.srt.model_executor.model_runner`; `ModelRunner.load_model(self)` | `:88`, `:479`, `:521-546` | `model_runner.py:311`, `:1251` | main `:1340` | refuse |
| 15 | `ModelRunner.alloc_memory_pool(self, ...)` | `:480`, `:559` | `:954` | main `:1010` | refuse |
| 16 | `ModelRunner.init_attention_backends(self)` | `:481`, `:560` | `:1083` | main `:1153` | refuse |
| 17 | `ModelRunner.init_cuda_graphs(self, capture_decode_cuda_graph=True)` | `:482`, `:548-556` | `:1156` | main `:1240` | refuse |
| 18 | `...runner.decode_cuda_graph_runner.DecodeCudaGraphRunner` `.capture(self)`, `.capture_one_shape(self, size, ...)` | `:89`, `:501-506`, `:266-300` | `:219`, `:1117`, `:1236` | main `:250`, `:1204`, `:1321` | refuse; an import failure also refuses |
| 19 | `...runner.prefill_cuda_graph_runner.PrefillCudaGraphRunner` `.capture`, `.capture_one_shape(self, size, *, prefix_num_chunks)` | `:90` | `:291`, `:1625`, `:1682` | main `:325`, `:1792`, `:1853` | refuse |
| 20 | graph runner `.model_runner` (→ `.is_draft_worker`, for the role) | `:277-278` | `base_runner.py:230` | | silent (role `target`) |
| 21 | `...runner_backend_utils.breakable_cuda_graph.breakable_cuda_graph.BreakableCUDAGraphCapture._begin_new_segment(self)` | `:91`, `:303-339` | `:323`, `:383` | main `:376`, `:434` | logs "eager breaks will not be scoped" |
| 22 | `capture.cuda_graph._break_fns` (list; an eager fn is appended **just before** `_begin_new_segment`) | `:315-334` | `:283`, `:300` | main appends at `:309` and `:321`, both before `:324` `_begin_new_segment`; ok | silent (`getattr` → None) |
| 23 | `torch.cuda.CUDAGraph.capture_begin` (keys `role\|kind\|passN\|gM`, attr `shape`) | `:237-263` | SGLang calls it at `breakable_cuda_graph.py:384-402` | | |
| 24 | `sglang.srt.runtime_context.get_parallel()` `.tp_size`, `.tp_rank` | `:424-427` | `runtime_context.py:1277`, `ParallelContext` `:353` (dynamic `__getattr__`) | main `:1298` | **silent fallback to tp=1, rank=0** |
| 25 | `runtime_context.get_spec()` `.speculative_algorithm` | `:432-436` | `:1322`; field `arg_groups/fields/spec.py:31` | main `:1343` | silent: `None` |
| 26 | `get_spec().speculative_num_draft_tokens` (draft tokens = n − 1) | `_draft_tokens` `:585-592` | `spec.py:66` | | **silent 0**: rows and spec rows undercount under speculative decoding |
| 27 | module `sglang.srt.entrypoints.http_server`; `_wait_and_warmup` (the warmup thread's target, looked up by name at thread start) | `:87`, `:684-723` | `http_server.py:2481`, thread `:438` | v0.5.23 `:2572`; main `:2571` | logs; the warmup then counts as engine steps |
| 28 | `requests.post` (patched module-wide), only on the warmup thread, URL ending `/generate`, body with `text` or `input_ids`, no `rid` | `:697-713` | `http_server.py:46` `import requests`; posts at `:2416`, `:2470`; route `/generate` `:2331`; `input_ids` `:2342` | ok | silent: VLM warmups go to `/v1/chat/completions` and embedding warmups to `/encode`, so they are **not tagged** and count as served steps |

### B.3 Fields read from SGLang objects

| # | Field | ruppell | v0.5.22 | main |
| --- | --- | --- | --- | --- |
| 29 | `ScheduleBatch.reqs` | `step_fields` `:184`; `startup_kind` `:227` | `schedule_batch.py:2342` | `:1904` |
| 30 | `ScheduleBatch.forward_mode` (`ForwardMode` IntEnum) | `:185`, `:634` | `:2471` | `:2028` |
| 31 | `ForwardMode.is_extend()`, `.is_mixed()`, `.is_prebuilt()`, `.name` | `:190`, `:221`, `:634` | `forward_batch_info.py:196`, `:225`, `:249`, `:293` | **moved** to `model_executor/forward_mode.py:20` (`:46`, `:69`, `:106`); harmless, since the adapter never imports it |
| 32 | `ScheduleBatch.spec_algorithm.is_none()` | `:187` | `:2499` | `:2056` |
| 33 | `ScheduleBatch.extend_lens`, `.prefix_lens` | `:188-189` | `:2531`, `:2530` | `:2088`, `:2087` |
| 34 | `ScheduleBatch.seq_lens_cpu` (unset under spec-v2 overlap: fallback below) | `:196-198` | `:2516` | `:2073` |
| 35 | `Req.rid`, `.origin_input_ids`, `.output_ids` | `:186`, `:198` | `:1058`, `:1060`, `:1070` | `:489-501` |
| 36 | `Scheduler.waiting_queue` (truthiness) | `:621` | `scheduler.py:1291` (a list) | main `:1384` `IndexedReqList` with `__len__`: ok |
| 37 | `Scheduler.enable_overlap`, `.forward_stream` (`getattr`) | `:579-582` | `:495`; `forward_stream` used `:1185`, `:1660` (its assignment site was not found statically; probably dynamic) | `enable_overlap` gone after v1.0.0: both loops run on `forward_stream` |
| 38 | `ModelRunner.is_draft_worker` | `:532`, `:552` | `:358` | `:401` |
| 39 | `ModelRunner.model` | `:537` | `:1302` | |
| 40 | `ModelRunner.model_config.model_path` | `:438` | `configs/model_config.py:515` | |
| 41 | `ModelRunner.server_args.disable_overlap_schedule` | `:430`, `:442` | `arg_groups/fields/schedule.py:187` | |
| 42 | `HEALTH_CHECK` rid prefix (hard-coded copy) | `:94`, `:230` | `constants.py:12` | `:12` |

### B.4 Environment and launch

| # | Variable | ruppell | Effect |
| --- | --- | --- | --- |
| 43 | `DEBUG_CLR_GRAPH_PACKET_CAPTURE=0` (**set** at launch on ROCm 7.2.4 with `RUPPELL_SGLANG=1`) | `adapters/sglang/launch.py:14-24`; `cli.py:216-224`; `workarounds.py`'s entry `sglang_graph_packet_capture` | Keyed on the ROCm version, not SGLang's |
| 44 | `RUPPELL_SGLANG`, `RUPPELL_SGLANG_HOOKS`, `RUPPELL_SGLANG_SIGTERM_FLUSH` (ruppell's) | `:762`, `:536`, `:139` | |
| 45 | SIGTERM handling: SGLang's scheduler sets no handler, and code after `load_model` can replace ruppell's | `:121-165` | SGLang behaviour, re-taken in `get_next_batch_to_run` (`:620`) |
| 46 | shared state with the vLLM adapter: `_sampling`, `_detail_kinds` imported from `ruppell.adapters.vllm` | `:522` | internal coupling |
| 47 | `ForwardMode.PREBUILT` batches skipped | `:634` | |
| 48 | `ScheduleBatch` vs `ForwardBatch`: the adapter reads the scheduler's batch at `run_batch`, not the model runner's | — | one step per `run_batch` (several forwards under speculative decoding) |
| 49 | SGLang's `torch.compile` / piecewise path (`runner_backend_utils/tc_piecewise_cuda_graph`) | not covered | module hooks do not fire inside compiled regions |

### B.5 Collectives (`SGLANG_TARGETS`, `collectives.py:94-105`)

All 17 rows below are silent when renamed.

| # | Target | Methods | v0.5.22 | v0.5.23 / main |
| --- | --- | --- | --- | --- |
| 50 | `...device_communicators.custom_all_reduce_v2.CustomAllReduceV2` | `custom_all_reduce` | `:107`, `:367` | `:109`/`:113`, `:456`/`:462` |
| 51 | `...custom_all_reduce.CustomAllreduce` | `custom_all_reduce` | `:40`, `:309` | `:338`/`:342` |
| 52 | `...quick_all_reduce.QuickAllReduce` | `quick_all_reduce` | `:52`, `:247` | ok |
| 53-59 | `...pynccl.PyNcclCommunicator` | `all_reduce`, `outplace_all_reduce`, `all_gather`, `reduce_scatter`, `send`, `recv`, `broadcast` (7) | `:30`, `:143-371` | ok |
| 60-61 | `...pymscclpp.PyMscclppCommunicator` | `all_reduce`, `all_gather` | `:552`, `:1204`, `:1232` | ok |
| 62 | `...torch_symm_mem.TorchSymmMemCommunicator` | `all_reduce` | `:34`, `:151` | ok |
| 63 | `...pcie_ipc_ar.PcieIpcCommunicator` | `pcie_ipc_all_reduce` | `:195`, `:406` | ok |
| 64-65 | `aiter.dist.device_communicators.custom_all_reduce.CustomAllreduce` (selected by SGLang's `dispatch_custom_allreduce` on ROCm, `custom_all_reduce.py:345-395`, `SGLANG_USE_AITER_AR`, default true) | `custom_all_reduce`, `all_reduce` | AITER main `:1129`, `:2346`, `:2239`; the image's AITER is unverified | |
| 66 | `torch.distributed` (as in A.6) | 7 functions | | |

**Not targeted:** `triton_symm_mem_ag.py`, `vocab_gather.py`, and `GroupCoordinator` itself (by design).

### B.6 What happens on an unsupported SGLang

| Case | Behaviour |
| --- | --- |
| A scheduler signature differs | Logs "sglang adapter NOT active ... hooks do not match the scheduler" (`:601-604`); untraced. Tested offline |
| The model runner or a graph runner differs, or an import fails | Logs "NOT active ... model runner"; `ruppell.init` never runs, so the scheduler wrappers pass through (`:608-611`, `:634`) |
| Breakable capture missing | Logged, partial |
| Warmup function missing | Logged; warmups become engine steps |
| `runtime_context` API changed | **Silent wrong run fields** (rank 0, tp 1) and wrong spec rows (#24-26) |
| Plugin exceptions | SGLang catches them (`plugins/__init__.py:84`, `:136`) |

---

## Part C. Shared torch and Triton dependencies

### C.1 `adapters/tuning.py` (`RUPPELL_TUNING`, installed for vLLM only)

| # | Symbol | ruppell | Upstream main | On mismatch |
| --- | --- | --- | --- | --- |
| 1 | module `torch._inductor.runtime.triton_heuristics` | `tuning.py:218` | exists | `mod.CachingAutotuner` raises if missing (unguarded) |
| 2 | `CachingAutotuner.autotune_to_one_config(self, *args, **kwargs)` | `:134-160` | torch main `:2047` (also v2.9-v2.11) | |
| 3 | `CachingAutotuner.launchers`, `launcher.config`, `.kernel_hash`, `.fn.__name__` | `:137-157` | `:772`, `:845` | |
| 4 | `CachingAutotuner._release_static_launchers_except`, `._prune_compile_results_to_launcher` (optional, `getattr`) | `:143-149` | `:1886`, `:1264` | silent skip |
| 5 | `check_autotune_cache(configs, filename, inductor_meta)` replaced by a miss | `:162-166` | `:465` | |
| 6 | **new on torch main:** `CachingAutotunerPlugin.pre_autotune`, which can run "in place of `autotune_to_one_config()`" (`:559-620`) | — | | A plugin that short-circuits would bypass the pin (risk; which torch release first ships it is unverified) |
| 7 | module `triton.runtime.autotuner`; `Autotuner.prune_configs(self, kwargs)`, `.run` | `:172-215`, `:219` | Triton main `:19`, `:299`, `:232` | |
| 8 | `Autotuner.nargs`, `.arg_names`, `.keys`, `.base_fn`, `.fn`, `.cache` | `:183-211` | `:36-110` | |
| 9 | Triton `Config` `.kwargs`, `.num_warps`, `.num_stages`, `.num_ctas`, `.maxnreg` | `:89-96` | | |
| 10 | `fcntl` (Linux only) | `:33`, `:66-77` | | |

### C.2 Other torch dependencies the adapters share

| # | Symbol | ruppell |
| --- | --- | --- |
| 11 | `torch.cuda.CUDAGraph.capture_begin` (graph keys) | `vllm/__init__.py:124-145`; `sglang/__init__.py:237-263` |
| 12 | `CUDAGraph.capture_begin`/`capture_end` (open-capture count) | `collectives.py:195-227` |
| 13 | `torch.cuda.is_current_stream_capturing` | `collectives.py:257-261` |
| 14 | `torch.distributed.*` (7 functions), `get_world_size`, `get_rank` | `collectives.py:106`, `:188-189` |
| 15 | `torch.compiler.is_compiling` (hooks do nothing while Dynamo traces) | `torch_hooks.py:31-35` |
| 16 | `nn.Module.named_modules`, `register_forward_pre_hook`/`register_forward_hook` | `torch_hooks.py:43-`; `compiled.py:480-481` |
| 17 | Inductor program format (A.5 #55-58), shared with the Inductor adapter | `adapters/inductor/program.py` |

---

## Part D. Tests that cover the adapters

### D.1 Offline (no GPU; `PYTHONPATH=python python3 tests/<file>`)

**None of the offline tests reads a real vLLM or SGLang tree.**
- **What the fakes check:** the fake packages encode the pinned signatures. A new release passes them until the fakes
  are updated to its signatures.
- **What nothing offline checks:** the collective target names, and the compiled path's vLLM internals.

| Test | Adapter | What it verifies |
| --- | --- | --- |
| `tests/test_adapter_offline.py` | vLLM core | A fake `vllm` with the pin's signatures (`RUNNER` `:21-29`, `BREAKABLE`, `WARMUP`, `Worker`). It checks that: the post-import hook patches the runner, `add_eager`, `_warmup_kernels` and `Worker`; `initialize_kv_cache` is named; `RUPPELL_VLLM=0` leaves it alone; reordered `execute_model` params refuse with "NOT active". It also checks that named steps do not nest, that the warmup flag nests, and `step_fields` (kinds, context lengths, fingerprint order-independence) |
| `tests/test_sampling_offline.py` | vLLM (shared with SGLang) | `RUPPELL_DETAIL`, `RUPPELL_DETAIL_KINDS` step selection |
| `tests/gp/test_gp_offline.py` (`adapter_counter_steps` `:174-200`) | vLLM | Counter steps: on before begin, off after end, never on a sampled detail step |
| `tests/test_compiled_offline.py` | vLLM compiled | A fake Inductor program (torch 2.13 `Runner.call`, source comments, provenance handles) rewritten in place: two pieces share one program, `resolve` (source, op, between), `_scope_splitting`, `_scope_inlined` (`__vllm_inlined_submods__1`), `scope_name`, `pin_triton_cache`. It does **not** exercise `patch_backend`, `patch_codegen`, `patch_attention` or `patch_pieces` against vLLM's real classes |
| `tests/test_hooks_compiled.py` | vLLM compiled (needs torch) | Hooks inside a fullgraph `torch.compile` region: the compile succeeds, eager pushes per module, compiled pushes only around the region |
| `tests/test_inductor_offline.py`, `tests/test_inductor_dynamo.py` | `program.py` (shared) | Site parsing and the launch forms; wrappers under real Dynamo leave graphs unchanged |
| `tests/test_collectives_offline.py` | vLLM and SGLang collectives | The records on synthetic runs; `_wrap`'s input by parameter name (`adapter_input`), timing, capture counting, `RUPPELL_COLLECTIVE_MARK`. **Not** the `TARGETS`/`SGLANG_TARGETS` names |
| `tests/test_tuning_offline.py` | `tuning.py` | Fake Inductor and Triton autotuners across 4 processes: record, replay, unmatched, raced, no benchmark under the lock |
| `tests/test_sglang_adapter_offline.py` | SGLang | A fake `sglang` at v0.5.22's signatures (`SCHEDULER` `:22-33`, `MODEL_RUNNER`, `DECODE`, `PREFILL`, `BREAKABLE`, `HTTP` with `_wait_and_warmup` default-arg binding, `CustomAllReduceV2`). It checks the scheduler patch, the lazy model side, the graph runner, the warmup rid only on the warmup thread, the collective wrap, refusal on a renamed `run_batch` param, and `step_fields` (EXTEND, DECODE, MIXED, spec, no `seq_lens_cpu`, IDLE) and `startup_kind` |
| `tests/test_sglang_sigterm_offline.py` | SGLang | SIGTERM flush once and complete; chaining; `RUPPELL_SGLANG_SIGTERM_FLUSH=0`; re-taking a replaced handler |
| `tests/test_env_offline.py` | both | `ruppell env --plugins` declares both entry points in `DIR/site`; packet capture is turned off only with `RUPPELL_SGLANG=1` |
| `tests/test_workarounds_offline.py` | SGLang launch | `sglang_graph_packet_capture` applies only with the adapter on, on ROCm 7.2.4, without importing SGLang |
| `tests/test_fail_safe_offline.py` | both | `RUPPELL_FAIL_OPEN`; the platform support table |

### D.2 On GPU

Trace a small model (Qwen2.5-0.5B or Qwen3-0.6B, TP1 and TP2) under `ruppell run` with the adapter on, stop it
cleanly, and run `ruppell check RUN --expect-ranks N` (`validate/run_check.py`). Its criteria:
- worker processes with engine steps; the cross-rank merge (fingerprints); the schema;
- every replay joined or refused; ≥ 99% of replays joined per graph; no shared graph keys;
- attributed ≥ 95%; every kernel after step 1 in exactly one step; side streams owned; named startup steps; nothing
  outside steps before step 1;
- 0 dropped; records complete; the census;
- coverage ≥ 95% (decode on a layer-op key); granularity (layer ≥ 80%, top scope ≤ 50%);
- with the client's phases, running against the client's in flight; with a witness, its counts and times; with two
  servers' greedy outputs, that they are identical.

Also compare greedy outputs with an untraced server of the same release under the same load. For SGLang, stop with
SIGTERM; for vLLM, serve with `--shutdown-timeout 60`. `tests/probes/graph_probe` checks the runtime alone.

---

## Part E. Docs that state supported versions

Update these when a version is added or dropped:

| Doc | What it says |
| --- | --- |
| `README.md`, "Switches" (`RUPPELL_SGLANG`), "Platforms" and "Workloads traced so far" | the SGLang version; vLLM's v2 runner (DeepSeek V4.1 Flash at TP4, Qwen3); the compiled path since 0.9.0 |
| `docs/features.md`, "Adapters" | vLLM's v2 runner with graphs or `-O2`; SGLang "pinned to v0.5.22" |
| `docs/limitations.md` | the vLLM versions traced; "other vLLM versions may move the wrapped methods (the adapter checks their signatures and refuses...)", which overstates refusal: the compiled-path, collective and V1-runner cases are silent (A.7) |
| `docs/adapting-frameworks.md` | vLLM's and SGLang's five things |
| `docs/tracelens.md`; `docs/related-tools.md` | steps exported as `gpu_user_annotation`; vLLM's detailed annotation upstream since 0.26 (absent in v0.25.0, present in v0.26.0) |
| `.claude/skills/ruppell-profile/SKILL.md`, its route table; `targets/sglang.md` | the versions traced per target |
| `.claude/skills/ruppell-profile/new-target.md`, "Another framework version" | update the wrappers, keep the old version working, rerun the checks |

---

## Part F. Risk ranking: what is most likely to break on a new release

Ordered by likelihood times silence. Every item below passes the signature check today and fails **without a
message**.

1. **The vLLM compiled path** (A.5).
   - **What it rests on:**
     - Inductor's generated-code comments and `Runner.call`, which are torch-private and changed within torch 2.13;
     - vLLM's `codegen.compile_execution_fn` and the `__vllm_inlined_submods__<i>` naming;
     - `VllmBackend.split_gm` / `piecewise_graphs`, and `PiecewiseBackend.graph` / `piecewise_compile_index`.
   - **When one moves:** kernels fall back to `model` or `compiled.piece`, and only the granularity check notices.
   - **Today:** all present on main, v0.33rc3 and v0.32.
2. **Which runner vLLM picks** (A.4 #34).
   - **What goes wrong:** V1 is selected, through ROCm defaults, missing Triton or unsupported features, and the
     adapter is silently absent.
   - **On main:** the ROCm V1 list is gone, but the "unsupported features" fallback remains.
3. **Collective targets** (A.6, B.5).
   - **What goes wrong:** a renamed method or a new backend loses its marks silently, and `_wrapped` is never
     reported.
   - **Already missing at the pin:** FlashInfer PCIe-IPC all-reduce, and AITER's fused all-reduce + RMSNorm paths.
4. **The step protocol, not just the signatures** (A.2 #7-8, #17; B.2 #13).
   - **vLLM:** the adapter assumes `execute_model` returns None and `sample_tokens` follows, and that every startup
     driver of `execute_model` runs inside `Worker.compile_or_warm_up_model` (main added `run_kv_cache_sizing_warmup`;
     it is inside, so still ok).
   - **SGLang:** the adapter assumes the overlap loop's order.
   - **Not checked:** a reordering moves step boundaries silently.
5. **SGLang's private APIs.**
   - **What can move:** the `Scheduler` methods (`launch_batch_sample_if_needed`, `on_idle`), the `ScheduleBatch`
     field names, `BreakableCUDAGraphCapture._break_fns` / `_begin_new_segment`, and `runtime_context.get_parallel` /
     `get_spec` (a recent API, with a silent tp=1/rank-0 fallback).
   - **Pace:** SGLang releases every 2-3 weeks (v0.5.20 on 09-18, v0.5.21 on 10-02, v0.5.22 on 10-19, v0.5.23 on
     11-02).
   - **v0.5.23 and main pass every check above.** Already moved on main, harmlessly: `waiting_queue`
     (`IndexedReqList`) and `ForwardMode` (now in `forward_mode.py`).
6. **The SGLang warmup tagging** (B.2 #27-28).
   - **What it rests on:** the warmup thread's target name, the global `requests.post`, and the `/generate` body
     shape.
   - **Already uncovered:** VLM and embedding warmups.
7. **`tuning.py`'s Inductor and Triton internals** (C.1).
   - **What can move:** private methods, and torch main's new `CachingAutotunerPlugin.pre_autotune` hook.
   - **SGLang has no tuning pin at all.**

**Most stable:**
- the entry-point groups (`vllm.general_plugins`, `sglang.srt.plugins`);
- `torch.cuda.CUDAGraph.capture_begin`;
- the `SchedulerOutput` fields, unchanged from the pin to main.

---

## Part G. Step annotation formats TraceLens consumes

### G.1 vLLM (source of truth: `Worker.annotate_profile`)

**Where it lives:**

| | Pin | main `463e23b` |
| --- | --- | --- |
| `Worker.annotate_profile` | `vllm/v1/worker/gpu_worker.py:1000-1111`, used at `:1182` | `:1419-1530`, used at `:1566` |
| `compute_iteration_details` | `vllm/v1/utils.py:816` (`IterationDetails` `:799`) | `:848` |
| `CachedRequestData.is_context_phase` | `vllm/v1/core/sched/output.py:182-184` | `:195-197` |

**Changes since the pin:**
- `compute_iteration_details` changed only in its docstring.
- One functional change: the gate `self.profiler.is_running` (pin `:1007`) became `self.profiler.should_annotate`
  (main `:1427`; already in v0.31.0 and v0.32.0).
  - On main, `TorchProfilerWrapper.should_annotate = running and records CPU activity` (`vllm/profiler/wrapper.py:458-465`).
- The rest is unchanged.

**When it is emitted: only while vLLM's own profiler runs.**
- **The gate:**
  - `self.profiler` is created on the first `/start_profile` (pin `gpu_worker.py:1235-1281`);
  - `profiler.step()` then runs every step;
  - nothing is emitted unless the profiler is running (pin) or `should_annotate` (main).
- **What carries it, by profiler:**
  - torch: `torch.profiler.record_function(name)` (pin `profiler/wrapper.py:353-354`);
  - `cuda`: an NVTX range;
  - proton: a scope.
- **What it covers:** it wraps only `model_runner.execute_model` inside `Worker.execute_model`. It does **not** cover
  `sample_tokens`, so under the v2 runner, sampling (and drafting, done in `sample_tokens`) falls outside it.
  - TraceLens's `sample_<n>_context_...` pattern comes from TraceLens's own vLLM patches; neither the pin nor main
    emits it.
- **The detailed variant:** `profiler_config.detailed_trace_annotation=True` (pin `vllm/config/profiler.py:105`;
  "requires profiler 'torch'"), upstream since **v0.26.0** (absent in v0.25.0).

**How each request is classified** (`compute_iteration_details`):
- **Context:** the request is in `scheduled_new_reqs`, or `scheduled_cached_reqs.is_context_phase(req_id)`, which is
  `num_output_tokens == 0` (so a chunked-prefill continuation counts as context).
- **Generation:** everything else.
- **Tokens:** `num_scheduled_tokens[req_id]` per request.
- **Iteration details:** `num_ctx_requests`, `num_ctx_tokens`, `num_generation_requests`, `num_generation_tokens`.

**Simple annotation:**

    execute_context_{num_ctx_requests}({num_ctx_tokens})_generation_{num_generation_requests}({num_generation_tokens})

**Detailed annotation.** Per request: `query_len = num_scheduled_tokens[r]` and
`seq_len = num_computed_tokens[r] + query_len`, where `num_computed_tokens` comes from `NewRequestData` or, for cached
requests, from `CachedRequestData.num_computed_tokens`. Then, per phase (`ctx`/`gen`, split as above):
- `sk = Σ seq_len`
- `sqsq = Σ query_len²`
- `sqsk = Σ query_len·seq_len`

With `total = Σ query_len` over all requests:

    execute_{total}_context_{nctx}(sq{ctx_tokens}sk{ctx_sk}sqsq{ctx_sqsq}sqsk{ctx_sqsk})_generation_{ngen}(sq{gen_tokens}sk{gen_sk}sqsq{gen_sqsq}sqsk{gen_sqsk})

**What ruppell does:** the vLLM adapter's `step_annotation` computes the detailed form at step time,
into the step fields as `annotation`.
- **Phase rule:** vLLM's, through `scheduled_cached_reqs.is_context_phase` (or `num_output_tokens == 0` where that
  method is missing), never ruppell's `kind` (decode iff `scheduled == 1 + spec`).
- **Per request:** `query_len` from `num_scheduled_tokens`, `seq_len` from the same `num_computed_tokens` map
  `step_fields` builds.

### G.2 SGLang (sources of truth: `build_step_span_name` and `build_detailed_annotation_suffix`)

**Where it lives** (v0.5.22):

| Function | v0.5.22 | v0.5.23 / main |
| --- | --- | --- |
| `build_step_span_name` | `python/sglang/srt/utils/profile_utils.py:462-500` | `:462` / `:463`, same logic |
| `build_detailed_annotation_suffix`, `set_detailed_annotations_enabled` | `python/sglang/srt/model_executor/step_span_utils.py:37-140` | `:75`, same |
| emitted in `ModelRunner.forward` | `model_executor/model_runner.py:1804-1807` | v0.5.23 `:1833`, main `:1893` |
| `profile_range` (`record_function` only when `torch.autograd._profiler_enabled()`) | `utils/nvtx_utils.py:84-98` | |

**Not `scheduler_profiler_mixin.py`:** at v0.5.22 that mixin is gone; the profiler manager is
`managers/scheduler_components/profiler_manager.py`.

**The label:**
- `stage`:
  - `DRAFT` for any forward of a draft model runner (`:485`);
  - `VERIFY` for `ForwardMode.TARGET_VERIFY` (`:487`);
  - else `mode.name` (`EXTEND`, `DECODE`, `MIXED`, `IDLE`, ...).
- The form:

      step[{stage} bs={forward_batch.batch_size} toks={extend_num_tokens}]   # EXTEND only
      step[{stage} bs={bs}]                                                  # every other mode

- **No `TARGET_VERIFY` upstream:** upstream never writes `step[TARGET_VERIFY ...]`. TraceLens calls that form "older
  builds".
- **Other SGLang spans:**
  - `step[DRAFT_LOOP raw_bs=.. bs=.. topk=..]` in `speculative/frozen_kv_mtp_cuda_graph_runner.py:457`;
  - the stage spans `scheduler.<stage>`, including **`scheduler.run_batch`**, from
    `observability/scheduler_stage_metrics.py:166-172` (`@scheduler_stage_method`, decorating `Scheduler.run_batch`
    at `scheduler.py:4489`).

**The detailed form is upstream.**
- **First release:** `step_span_utils.py` first appears in **v0.5.19** (absent in v0.5.17 and v0.5.18; checked on
  GitHub).
- **TraceLens's patches:** they add the same suffix for 0.5.13-0.5.17 (`step_span_utils.patch`, `model_runner.patch`,
  `profiler_manager.patch`). Their `sglang_0_5_18/` set adds only shape discovery (`profile_utils.patch`,
  `profiler_manager.patch`, `io_struct.patch`: `shape_discovery`).
- **How it is switched on:** by `/start_profile` with `detailed_annotations: true` (`managers/io_struct.py:2378`). The
  profiler manager calls `set_detailed_annotations_enabled` at start and stop (`profiler_manager.py:164-168`, `:283`,
  `:322`, `:410`).

The suffix is computed from the **`ForwardBatch`** (CPU mirrors), appended after a space before `]`:
- **DECODE and TARGET_VERIFY:**
  - `nq` = `spec_info.num_tokens_per_req`, else 1;
  - `nkv` = `seq_lens_cpu[i]`;
  - suffix: `g_sq=Σnq g_sqsq=Σnq² g_sqsk=Σnq·nkv g_sk=Σnkv`.
- **EXTEND and DRAFT_EXTEND_V2:**
  - `nq` = `extend_seq_lens_cpu[i]`;
  - `nkv` = `extend_prefix_lens_cpu[i] + nq`;
  - suffix: `c_sq=.. c_sqsq=.. c_sqsk=.. c_sk=..`.
- **MIXED:** an extend of length 1 counts as generation, everything else as context:
  `c={#ctx} g={#gen} c_sq= c_sk= c_sqsq= c_sqsk= g_sq= g_sk= g_sqsq= g_sqsk=`.
- **Anything else, or missing CPU mirrors:** no suffix.

**A mismatch to verify with TraceLens.**
- **What the parser does:** for `VERIFY`/`TARGET_VERIFY`, TraceLens's `_fill_sglang_detailed` sets
  `generation_sum = c_sq` (`annotation_utils.py:243-244`). Its comment says "the roofline patch emits them as `c_*`",
  and its example is `step[TARGET_VERIFY bs=32 c_sq=128 ...]`.
- **What SGLang emits:** upstream v0.5.19-main emits verify aggregates as **`g_*`**, and so does TraceLens's own 0.5.13
  patch, whose comment says verify "stays generation (`g_`)".
- **The result:** on upstream labels, TraceLens's `generation_sum` for VERIFY is 0. The `g_*` fields are still filled.
- **Unverified:** which emitter writes `c_*` for verify; not found.

**Mapping to what ruppell records:**
- **The batch:** ruppell's SGLang adapter reads the **`ScheduleBatch`** at `Scheduler.run_batch`, while SGLang's spans
  are per `ModelRunner.forward`.
  - `extend_lens` ≈ `extend_seq_lens_cpu`;
  - `prefix_lens` ≈ `extend_prefix_lens_cpu`;
  - the speculative width is `speculative_num_draft_tokens` (ruppell's `1 + spec`) ≈ `num_tokens_per_req` at verify.
- **Under speculative decoding:** one ruppell step contains several forwards (DRAFT…, VERIFY).

### G.3 TraceLens's parser (`TraceLens/TraceUtils/utils/annotation_utils.py` at `origin/main` `054c15a`)

**The regexes:**

| Name | Regex | Line |
| --- | --- | --- |
| `VLLM_DETAILED_PATTERN` | `execute_\d+_context_\d+\(sq\d+sk\d+sqsq\d+sqsk\d+\)_generation_\d+\(sq\d+sk\d+sqsq\d+sqsk\d+\)` | `:31-33` |
| `VLLM_NATIVE_PATTERN` | `execute_context_\d+\(\d+\)_generation_\d+\(\d+\)` | `:37` |
| `SGLANG_DETAILED_PATTERN` | `step\[(?:EXTEND\|DECODE\|MIXED\|(?:TARGET_)?VERIFY)\b[^\]]*sqsq=\d+[^\]]*\]`, `re.IGNORECASE` | `:45-48` |
| `SGLANG_NATIVE_PATTERN` | `step\[(?:EXTEND\|DECODE\|MIXED)\b.*\]`, `re.IGNORECASE` | `:52-54` |
| `SGLANG_VERIFY_PATTERN` | `step\[(?:TARGET_)?VERIFY\b[^\]]*\]` | `:63` |
| SGLang draft spans | `^draft$`, `^draft_extend$` | `:70-71` |
| `VLLM_SAMPLE_PATTERN` | `sample_\d+_context_\d+\(...\)_generation_\d+\(...\)` (TraceLens's vLLM patch, not upstream) | `:76-78` |
| `SGLANG_ENGINE_STEP_PATTERN` | `^scheduler\.run_batch$` | `:139` |
| `CAPTURE_PATTERN` | `capture_(\d+)_(.*)` | `:132` |
| ATOM and diffusion patterns | | `:81-85`, `:123-127`, `:135` |

**How the parsers read them:**
- **vLLM detailed** (`_fill_vllm_detailed` `:184-194`):
  - fields: context requests, `c_sq`, `c_sk`, `c_sqsq`, `c_sqsk`, generation requests, `g_*`;
  - `batch_size = c_sq + g_sq`;
  - the leading `execute_<total>` number is not read.
- **SGLang native** (`:205-219`):
  - it must be exactly `step\[(\w+)\s+bs=(\d+)(?:\s+toks=(\d+))?\]`, with no extra fields;
  - DECODE and VERIFY are generation (`g_sq = bs`); EXTEND and MIXED are context (`c_sq = toks`).
- **SGLang detailed** (`:222-253`): reads `bs`, `toks`, `c_*`, `g_*`, and for MIXED, `c=`/`g=`.
- **Format priority:** `FORMATS` `:312-321`.

**Which events, and which side** (verified in code):
- **CPU-side roots only.** Roots are taken only from events with `cat == "user_annotation"`: `ANNOTATION_CAT`
  (`annotation_utils.py:158`, `detect_utils.py:262`), in `find_known_annotations` (`:478-498`) and
  `find_spec_decode_annotations` (`:516-528`).
  - `EventIndex` keeps a `user_annotation` as an annotation only if its args have **no `Input Dims`**
    (`detect_utils.py:329-331`).
- **Tiers:** preferred `scheduler.run_batch` > detailed > native (`:143-156`).
  - When a preferred root (`scheduler.run_batch`) does not parse, it takes the name of the **single** known annotation
    contained in it (`root_detection.py:452-485`).
- **The GPU side: `gpu_user_annotation`, used only for attribution.**
  - `EventIndex` collects them (`detect_utils.py:336-337`) and indexes them by `args["External id"]`
    (`:388-391`).
  - A family of roots uses the `gpu_span` strategy (kernels starting inside the GPU spans) only if **every** root has
    a GPU span with the same `External id`; otherwise it uses CPU correlation (kernels launched by CPU ops inside the
    root) (`detect_utils.py:358-365`, `attributed_kernels` ≈`:427-438`).
- **The search order** (`find_iteration_roots`, `root_detection.py:633-`): known annotations (`:659`), then unknown
  `user_annotation` families by name skeleton (`:664`), then generic CPU-tree heuristics.
- **Consumers:**
  - `split_trace/root_detection.py:488-499`;
  - `Trace2Tree/trace_capture_merge_experimental.py:554-555`, `:787`;
  - `inference_trace_match/main.py:495`;
  - `add_logical_batch_size` (`annotation_utils.py:422-440`), which reads `event["annotation"]` on kernels.

### G.4 What ruppell's torch export writes today

**The source:** `export/torch_profiler.py`: the module's docstring (its paragraph on steps) and `_step_events`.
- **One event per engine step** (and per named step), `{"ph": "X", "cat": "gpu_user_annotation", ...}`:
  - `name`: `"step {id} {kind or phase} r{running_requests} rows{rows}"`;
  - `pid`: the lowest device pid; `tid` 0;
  - `ts`/`dur`: the GPU span from the begin marker's start to the end marker's end (`engine.py:1600-1627`);
  - `args`: the step's fields.
- **What is missing:**
  - no `user_annotation`;
  - no `External id`;
  - no vLLM or SGLang name format.
- **The result: TraceLens finds no known iteration roots in a ruppell export.**
  - It has no `user_annotation` to parse, and the GPU spans cannot be paired.
  - It falls to its generic heuristics (by code reading; not run).
- **CPU-side windows exist but are not exported:** the engine has them per step (`cpu_begin`/`cpu_end`,
  `engine.py:1623-1625`).

**What an export TraceLens consumes would add** (from the code above; not tried):
1. For each step:
   - a `user_annotation` (`ph: X`) on the step's host pid and tid, with `ts`/`dur` = the CPU step window;
   - `args = {"External id": k}`, with no `Input Dims`;
   - a `gpu_user_annotation` with the **same name** and the same `External id`, `ts`/`dur` = the GPU marker span.
2. The name, in the framework's own detailed form:
   - vLLM: `execute_N_context_n(sq..sk..sqsq..sqsk..)_generation_n(...)`, needing the vLLM phase rule and the
     per-request scheduled tokens (G.1);
   - SGLang: `step[MODE bs=.. c_*/g_*]`, in the forward-level form; or a `scheduler.run_batch` `user_annotation` that
     contains exactly one parseable `step[...]`.
3. **A coverage difference to state:** vLLM's own annotation spans only `execute_model`, while ruppell's step spans
   `execute_model` and `sample_tokens`, so ruppell's GPU span also includes sampling and drafting.
