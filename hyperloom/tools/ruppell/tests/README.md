# tests

## Offline tests (no GPU)

**All of them, in one command:**

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu    # any torch from 2.13; a CPU build is enough
pip install -e '.[test]'                                              # numpy, duckdb, pyarrow, yaml, reuse
python3 tests/run_offline.py                                          # --jobs 4 runs four at once
reuse lint
```

`tests/run_offline.py` runs every `tests/test_*.py` and `tests/gp/test_*.py`, each in its own process,
prints one line a file and the end of a failed one's output, and exits 0 only when all passed. Give it
file names to run a few.

**Under pytest:** `pytest tests` runs the same scripts, each as one test in a process of its own
(`tests/conftest.py`), and skips a script whose needs are not installed, with its reason. pytest is not
among the tests' needs: it is for a tree that holds a copy of this one and runs pytest over all of it.

**One of them:** from the repository root, `PYTHONPATH=python python3 tests/<file>`; each exits non-zero on a
failure. Most need only numpy; `test_db_offline.py`, `test_birdeye_offline.py` and
`test_view_db_offline.py` also need `duckdb` and `pyarrow` (`pip install -e '.[analysis]'`), and the few
that build or run torch code (`test_cpu_op_args_offline.py`, `test_hooks_compiled.py`,
`test_inductor_dynamo.py`) skip or need torch.

| File | What |
| --- | --- |
| `test_offline.py` | analysis and Chrome export on synthetic records: graph join, refusal on a changed replay sequence, steps, overlap lanes, flow structure |
| `test_multistream_offline.py` | graphs captured across streams, joined in the runtime's order: depth-first, or level by level |
| `test_copies_offline.py`, `test_ranges_offline.py`, `test_collectives_offline.py`, `test_nccl_plugin_offline.py`, `test_rccl_channel_events_offline.py` | memory copies, ROCTX ranges, collective calls, the NCCL/RCCL profiler plugin, and `ruppell run`'s choice of RCCL channel events |
| `test_db_offline.py` | the run database: every source's table through it equals its reader's; one worker against one per process; rebuild rules and the lock; the SQL views and the `db`/`sql` CLI; the rules; the witness in SQL against the Python witness, field for field |
| `test_birdeye_offline.py` | birdeye, ruppell's basic built-in report |
| `test_view.py` | the viewer: index of a synthetic multi-rank run (stalls found as host blocks and comm waits), tiles, C++ bucketing against numpy, analysis, HTTP |
| `test_view_agent_offline.py`, `agent_fake.py` | the viewer's agent against a stand-in client: the requests and cache breakpoints, the append-only conversation, every tool, the refusals, pictures of the timeline, the HTTP routes |
| `test_view_markers_offline.py` | the viewer's markers: the store and its refusals, revisions, viewers and processes adding at once, the lock, an unwritable run directory, a re-index, the HTTP routes and their guards |
| `test_view_db_offline.py` | the viewer's index folded into the run database: the bundle built by the database's workers, by the index's own workers, and analysed in turn (`RUPPELL_INDEX_DB=0`) is the same, byte for byte; the database the index built equals `ruppell db`'s |
| `test_adapter_offline.py`, `test_sampling_offline.py`, `test_compiled_offline.py`, `test_tuning_offline.py` | the vLLM adapter against fake vLLM modules: plumbing, detail sampling, compiled-region scopes, the tuning pin |
| `test_sglang_adapter_offline.py`, `test_sglang_sigterm_offline.py` | the SGLang adapter against fake SGLang modules, and its SIGTERM flush |
| `test_torch_profiler_offline.py` | ruppell behind the server's own profile control: which steps vLLM's and SGLang's window records and exports |
| `test_dlrm_adapter_offline.py`, `test_backward_offline.py` | the DLRMv4 training adapter, and backward attribution |
| `test_inductor_offline.py`, `test_inductor_dynamo.py`, `test_hooks_compiled.py` | the Inductor adapter, its region wrappers under real Dynamo, and module hooks inside a `torch.compile` region |
| `test_cpu_ops_default_offline.py`, `test_cpu_op_args_offline.py` | the CPU op tree's default, and its op arguments against the torch profiler's |
| `test_check_offline.py`, `test_phases_offline.py` | `ruppell check`, and client phases of several intervals (with `sgl/bench_phases.py`) |
| `test_env_offline.py`, `test_fail_safe_offline.py`, `test_rocm_early_offline.py` | running inside a host: `ruppell env` against `ruppell run`, failing safe, the start-up hook's chain |
| `test_installed_offline.py` | a wheel built from the tree and installed elsewhere: it holds the schemas, the start-up hook and the viewer's page, and `check`, `index`, `view` and `env` work from it |
| `test_records_layout_offline.py` | the eleven record layouts of `runtime/src/records.h` against the dtypes that read them, member by member, and against the compiler's own layout |
| `test_tool_contract_offline.py` | the tool library and the package as one build: the build mark read from the file, a library of another build refused at the launch and when loaded, the same failing open |
| `test_sdk_version_offline.py` | the ROCm tool's rule for the profiler SDK it runs under, compiled without an SDK: tested, another minor, untested, another ABI |
| `test_workarounds_offline.py`, `test_rocm_graph_capture_offline.py` | the workaround registry and version detection, and the HIP graph packet capture switch |
| `test_gp_records_offline.py`, `gp/test_gp_offline.py`, `gp/test_gp_derived_offline.py`, `gp/test_gp_activity_offline.py` | gray-parrot, the hardware counters: the record layout, the sets, counter steps, derived metrics and the counters table, device activity |

## Tools and GPU programs

| File | What | Where it runs |
| --- | --- | --- |
| `check_trace.py` | Trace Event Format structure, and Perfetto's trace processor load | anywhere |
| `probes/graph_probe.hip` | the runtime test program: a scoped 8-kernel graph replayed per step, scoped eager kernels on a second stream, a scoped setup step; `runtime/build.sh` builds it as `graph_probe` unless `RUPPELL_BUILD_PROBES=0` | GPU node |
| `probes/ranges_unit.cpp` | a host-only check of the range recorder (`runtime/src/ranges.h`) | anywhere with g++ |
| `gp/probe_check.py` | what a gray-parrot run's records answer: coverage per counter step, steps by role, kernels, files, the witness against `rocprofv3`, the device service | anywhere, on a run's records |
| `gp/device_exit_check.sh` | `graph_probe` under `RUPPELL_DEVICE_COUNTERS=activity` exits cleanly and leaves readable records | ROCm GPU node |
| `sgl/bench_phases.py` | SGLang's client results (`sglang.bench_serving`) as the phases file `ruppell check --aiperf` and the census read | anywhere |
| `viewers/` | `chrome://tracing`'s own importer in headless Chrome; the viewer on a real run against its census; the viewer's screens | Windows with Chrome; anywhere with a browser |

## What the probe checks

`graph_probe` under `ruppell run`, with `rocprofv3` in the same process ([QUICKSTART](../QUICKSTART.md),
section 8), then `ruppell export` and `ruppell witness`:

| Test | Program | Passes when |
| --- | --- | --- |
| (a) graph attribution | 8 scoped graph kernels, replayed every step | every replayed dispatch attributed to its node and scope |
| (b) mixed work | eager kernels on a second stream | every dispatch attributed; streams on separate tracks |
| (c) markers | probe and `examples/torch_graph_demo.py` | every dispatch inside exactly one step |
| (d) buffers | the probe at its full dispatch rate | zero drops |
| (e) witness | probe and demo under `rocprofv3` in the same process | dispatch counts equal; GPU time per kernel within 3% |

Results are recorded with the ruppell commit and runtime library digest (`run.json`).
