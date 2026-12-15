#!/bin/bash
# A bench script with the training test contract and no GPU: it writes $RGPU_OUT/result.json for HL_MODE and records
# its arguments, environment and the tree it ran in. FAKE_FAIL=oom fails as an out-of-memory, FAKE_FAIL=hang sleeps,
# FAKE_TPS sets the throughput, FAKE_NAN counts NaN iterations, FAKE_GRAD_SCALE scales one parameter group's gradient
# norm and FAKE_NO_GRADS writes none. The kernel_check mode records the tests it was given and passes them; FAKE_KERNEL
# fails one and FAKE_KERNEL=none collects none. A tps.txt in the tree sets the throughput as FAKE_TPS does. The smoke
# mode passes on every host (FAKE_HOST) but FAKE_RGPU_FAIL_HOST; the netcheck mode reports the fixture's bandwidths on
# node 0, scaled by FAKE_NET_SCALE; the memory mode reports FAKE_MEM_RUN and FAKE_MEM_TARGET GB in total.
set -euo pipefail
echo "args: $*" > "$RGPU_OUT/train.log"
case "${FAKE_FAIL:-}" in
  oom) echo "torch.OutOfMemoryError: HIP error: out of memory" >> "$RGPU_OUT/train.log"; exit 1 ;;
  gpu) printf '%s\n%s\n' "HW Exception by GPU node-2 reason: HSA_STATUS_ERROR_HW_EXCEPTION" "RuntimeError: rank 3 failed" \
          >> "$RGPU_OUT/train.log"; exit 1 ;;
  port) printf '%s\n%s\n' "torch.distributed.DistNetworkError: The server socket has failed to listen on any local network address. port: 1234, useIpv6: false, code: -98, name: EADDRINUSE, message: address already in use" \
          "torch.distributed.elastic.multiprocessing.errors.ChildFailedError:" >> "$RGPU_OUT/train.log"; exit 1 ;;
  hang) sleep 30 ;;
esac
case "$HL_MODE" in
  canary)
    mkdir -p "$HL_ROOT/canary"
    SEEN=$(ls "$HL_ROOT/canary" | tr '\n' ' ')
    MARKER=${RGPU_RUN_ID:-local}-$$
    touch "$HL_ROOT/canary/$MARKER"
    [ -n "${FAKE_CANARY_PRIVATE:-}" ] && SEEN=""
    printf '{"host": "fabric-7", "marker": "%s", "markers_seen": [%s], "shared_writable": true, "root_fs": "%s", "gpus": 8, "tmp_free_gb": 500}\n' \
      "$MARKER" "$(for m in $SEEN; do printf '"%s",' "$m"; done | sed 's/,$//')" "${FAKE_ROOT_FS:-xfs}" > "$RGPU_OUT/canary.json"
    echo '{"completed": true}' > "$RGPU_OUT/result.json"; exit 0 ;;
  smoke)
    mkdir -p "$RGPU_OUT/preflight/smoke"
    STATUS=PASS
    if [ "${FAKE_HOST:-}" = "${FAKE_RGPU_FAIL_HOST:-none}" ]; then
      # With FAKE_RGPU_FAIL_HOST_ONCE, only the first window's smoke check sees that host fail.
      if [ -z "${FAKE_RGPU_FAIL_HOST_ONCE:-}" ]; then
        STATUS=FAIL
      elif [ ! -e "$FAKE_RGPU_FAIL_HOST_ONCE" ]; then
        STATUS=FAIL; touch "$FAKE_RGPU_FAIL_HOST_ONCE"
      fi
    fi
    echo "{\"host\": \"${FAKE_HOST:-local}\", \"status\": \"$STATUS\", \"fail_reasons\": [\"xgmi link down\"]}" \
      > "$RGPU_OUT/preflight/smoke/${FAKE_HOST:-local}.json"
    echo '{"completed": true}' > "$RGPU_OUT/result.json"; exit 0 ;;
  netcheck)
    if [ "${NODE_RANK:-0}" = 0 ]; then
      python3 -c "
import re, sys
scale = float(sys.argv[2])
text = open(sys.argv[1]).read()
print(re.sub(r'(?<=\| )(\d+\.\d+)', lambda m: f'{float(m.group(1)) * scale:.2f}', text))" \
        "$FAKE_FIXTURES/preflight_2n_perf.md" "${FAKE_NET_SCALE:-1}" > "$RGPU_OUT/preflight.md"
    fi
    echo '{"completed": true}' > "$RGPU_OUT/result.json"; exit 0 ;;
  projection)
    if [ -n "${FAKE_PROJECTION_FAILS:-}" ]; then
      while IFS='|' read -r name _ _; do mkdir -p "$RGPU_OUT/projections/$name"; echo "ImportError: origami" > "$RGPU_OUT/projections/$name/memory.log"; done < "$HL_PROJECTIONS"
      echo '{"completed": true}' > "$RGPU_OUT/result.json"; exit 0
    fi
    # A layout's memory falls with its pipeline stages; its speed falls with an expert group past a node and rises
    # with the stages and a micro-batch of 2.
    python3 - "$HL_PROJECTIONS" "$RGPU_OUT/projections" <<'PY'
import os, re, sys
for line in open(sys.argv[1]):
    name, nodes, ranks, args = line.rstrip("\n").split("|", 3)
    size = {key: int(value) for key, value in re.findall(r"--(\w+) (\d+)", args)}
    pp, ep, mb = size["pipeline_model_parallel_size"], size["expert_model_parallel_size"], size["micro_batch_size"]
    memory = 60 + 180 / pp + (40 if mb == 2 else 0)
    tokens = 4000 - 500 * (ep // 8 - 1) + 10 * (pp - 1) + (200 if mb == 2 else 0)
    out = os.path.join(sys.argv[2], name)
    os.makedirs(out)
    open(os.path.join(out, "memory.log"), "w").write(
        f"  Param+Optimizer Memory: 1.0 GB\n  Activation Memory (per batch size 1, seq len 4096): 1.0 GB\n"
        f"  Projected Total Memory: {memory} GB\n")
    open(os.path.join(out, "performance.log"), "w").write(
        f"   Iteration Time: 16000.0 ms (from pipeline simulation)\n   Tokens/s/GPU: {tokens:,}\n")
PY
    echo '{"completed": true}' > "$RGPU_OUT/result.json"; exit 0 ;;
  memory)
    for which in run target; do
      total=$([ $which = run ] && echo "${FAKE_MEM_RUN:-80}" || echo "${FAKE_MEM_TARGET:-240}")
      printf '  Param+Optimizer Memory: 60.0 GB\n  Activation Memory (per batch size 1, seq len 4096): 10.0 GB\n  Projected Total Memory: %s GB\n' \
        "$total" > "$RGPU_OUT/memory-$which.log"
    done
    echo "$*" > "$RGPU_OUT/memory-args.txt"
    echo '{"completed": true}' > "$RGPU_OUT/result.json"; exit 0 ;;
esac
if [ "$HL_MODE" = perf ] && [ -n "${FAKE_OOM_MB2:-}" ] && [[ "${HL_SCALE_ARGS:-}" == *"--micro_batch_size 2"* ]]; then
  echo "torch.OutOfMemoryError: HIP error: out of memory" >> "$RGPU_OUT/train.log"; exit 1
fi
if [ "$HL_MODE" = perf ] && [ "${FAKE_PERF_FAIL:-}" = oom ]; then
  echo "torch.OutOfMemoryError: HIP error: out of memory" >> "$RGPU_OUT/train.log"; exit 1
fi
if [ -n "${FAKE_FAIL_ONCE:-}" ] && [ "$HL_MODE" = perf ] && [ -z "${HL_ITERS:-}" ] && [ ! -e "$FAKE_FAIL_ONCE" ]; then
  touch "$FAKE_FAIL_ONCE"; echo "EADDRINUSE: address already in use" >> "$RGPU_OUT/train.log"; exit 1
fi
[ -f tps.txt ] && FAKE_TPS=$(cat tps.txt) && export FAKE_TPS
if [ "$HL_MODE" = kernel_check ]; then
  python3 - "$*" <<'PY' > "$RGPU_OUT/result.json"
import json, os, sys
tests = sys.argv[1].split()
outcome = os.environ.get("FAKE_KERNEL", "")
if outcome == "none":
    print(json.dumps({"completed": False}))
else:
    failed = 1 if outcome == "fail" else 0
    failures = [f"{tests[0]}::test_backward: grad_x mismatch"] if failed else []
    check = {"tests": len(tests), "passed": len(tests) - failed, "failed": failed, "errors": 0, "skipped": 0,
             "failures": failures}
    print(json.dumps({"completed": True, "kernel_check": check, "ran": tests}))
PY
  [ "${FAKE_KERNEL:-}" = none ] && exit 1
  exit 0
fi
if [ "$HL_MODE" = profile ] && [ -z "${FAKE_NO_TRACE:-}" ]; then
  mkdir -p "$RGPU_OUT/trace"
  python3 - "$RGPU_OUT/trace/rank-0.json.gz" <<'PY'
import gzip, json, sys
kernels = [
    ("kernel", "Cijk_Alik_Bljk_BBS_BH_MT256x256", 600.0, 1),
    ("kernel", "Cijk_Alik_Bljk_BBS_BH_MT256x256", 400.0, 1),
    ("kernel", "ncclDevKernel_ReduceScatter_Sum_bf16", 300.0, 2),
    ("kernel", "deepep_dispatch_kernel", 200.0, 3),
    ("kernel", "fmha_bwd_kernel", 250.0, 4),
    ("gpu_memcpy", "Memcpy DtoD (Device -> Device)", 50.0, 5),
]
mm = {"External id": 1, "Input Dims": [[4096, 2880], [2880, 5760]], "Input type": ["c10::BFloat16", "c10::BFloat16"]}
events = [{"ph": "X", "cat": "cpu_op", "name": "aten::mm", "pid": 1, "tid": 1, "ts": 0.0, "dur": 50.0, "args": mm}]
ts = 100.0
for n, (cat, name, dur, external) in enumerate(kernels):
    link = {"correlation": 100 + n, "External id": external}
    events.append({"ph": "X", "cat": "cuda_runtime", "name": "hipLaunchKernel", "pid": 1, "tid": 1,
                   "ts": n * 10.0 + (1.0 if external == 1 else 60.0), "dur": 2.0, "args": link})
    events.append({"ph": "X", "cat": cat, "name": name, "pid": 0, "tid": 7, "ts": ts, "dur": dur,
                   "args": {**link, "stream": 7, "device": 0}})
    ts += dur + 10.0
with gzip.open(sys.argv[1], "wt") as handle:
    json.dump({"traceEvents": events}, handle)
PY
fi
python3 - "$HL_MODE" "$*" "$(cat marker.txt 2>/dev/null || echo none)" <<'PY' > "$RGPU_OUT/result.json"
import json, os, re, sys
mode, args, marker = sys.argv[1], sys.argv[2], sys.argv[3]
tps = float(os.environ.get("FAKE_TPS", "17584"))
# The last of repeated overrides wins, as Primus's command line reads them.
stages = re.findall(r"--pipeline_model_parallel_size (\d+)", os.environ.get("HL_SCALE_ARGS", ""))
tps += 1000 * (int(stages[-1]) - 1) if stages else 0
loss = [12.28918, 12.29056, 11.44917, 10.7746, 10.36795, 10.12875, 9.72034, 9.287173, 8.844587, 8.487016]
grads = {"L1/mlp.experts.linear_fc1.weights": 0.03963 * float(os.environ.get("FAKE_GRAD_SCALE", "1")),
         "embedding.word_embeddings.weight": 2.18028, "output_layer.weight": 2.22523}
extra = {} if mode != "loss" or os.environ.get("FAKE_NO_GRADS") else {"grad_norms": grads}
print(json.dumps({
    **extra,
    "output_throughput": tps, "step_ms_median": 18600.0, "peak_mem_gb": float(os.environ.get("FAKE_PEAK", "135.6")), "tflops_median": 300.0,
    "completed": True, "skipped_total": 0, "nan_total": int(os.environ.get("FAKE_NAN", "0")),
    "per_iter": {"iteration": list(range(1, 11)), "loss": loss, "grad_norm": [3.0] * 10},
    "hl_mode": mode, "args": args, "marker": marker, "knob": os.environ.get("KNOB", ""),
    "scale": os.environ.get("HL_SCALE_ARGS", ""),
}))
PY
