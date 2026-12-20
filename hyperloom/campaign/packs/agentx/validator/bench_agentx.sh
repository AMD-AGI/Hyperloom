#!/usr/bin/env bash
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
# AgentX agentic-coding bench — model-agnostic.
#
# Arbor injects: PORT, MODEL_PATH, MODEL_NAME, CONCURRENCY, NUM_PROMPTS, BENCH_OUTPUT
# Campaign config server_env provides: FRAMEWORK, MODEL_PREFIX, PRECISION, SPEC_DECODING,
#   TP, EP_SIZE, DCP_SIZE, PP_SIZE, PCP_SIZE, DP_SIZE, GPU_COUNT, DP_ATTENTION, KV_OFFLOADING, DURATION, IMAGE,
#   RUNNER_TYPE, etc.
#   The parallelism sizes are the arm's, as CI sets them: InferenceX's aggregation divides by them per GPU.
# AGENTX_TOKENIZER (optional): where aiperf loads the tokenizer, when MODEL_PATH is not a directory here.
# AGENTX_CLIENT (optional): `lib` or `infx`, when the InferenceX checkout holds both of its layouts (below).
#
# Server is already running — this script only runs the aiperf trace replay.

set -euo pipefail

: "${PORT:?Arbor must inject PORT}"
: "${MODEL_PATH:?Arbor must inject MODEL_PATH}"
: "${MODEL_NAME:?Arbor must inject MODEL_NAME}"
: "${CONCURRENCY:?Arbor must inject CONCURRENCY}"
: "${NUM_PROMPTS:?Arbor must inject NUM_PROMPTS}"
: "${BENCH_OUTPUT:?Arbor must inject BENCH_OUTPUT}"

INFMAX_CONTAINER_WORKSPACE="${INFMAX_CONTAINER_WORKSPACE:-/workspace/InferenceX}"

# ---- Which client the InferenceX checkout holds ----
# Its older layout has benchmarks/benchmark_lib.sh, whose functions run the replay (`lib`). Its current one has the
# `infx` package, at the checkout's root or under inferencex-e2e/, which runs it as `python3 -m infx.bench agentic`
# (`infx`). The older one is taken when both are there, so a campaign pinned to it measures as before; AGENTX_CLIENT
# names the other.
INFX_HOME=""
for dir in "$INFMAX_CONTAINER_WORKSPACE" "$INFMAX_CONTAINER_WORKSPACE/inferencex-e2e"; do
    if [ -d "$dir/infx/bench" ]; then
        INFX_HOME="$dir"
        break
    fi
done
CLIENT="${AGENTX_CLIENT:-}"
if [ -z "$CLIENT" ]; then
    if [ -f "$INFMAX_CONTAINER_WORKSPACE/benchmarks/benchmark_lib.sh" ]; then
        CLIENT=lib
    elif [ -n "$INFX_HOME" ]; then
        CLIENT=infx
    else
        echo "[bench_agentx] ERROR: $INFMAX_CONTAINER_WORKSPACE holds neither benchmarks/benchmark_lib.sh nor the" \
             "infx package (infx/bench, at its root or under inferencex-e2e/): INFMAX_CONTAINER_WORKSPACE must be an" \
             "InferenceX checkout" >&2
        exit 1
    fi
fi
case "$CLIENT" in
    lib)
        source "$INFMAX_CONTAINER_WORKSPACE/benchmarks/benchmark_lib.sh" ;;
    infx)
        if [ -z "$INFX_HOME" ]; then
            echo "[bench_agentx] ERROR: AGENTX_CLIENT is infx, and $INFMAX_CONTAINER_WORKSPACE has no infx/bench" >&2
            exit 1
        fi ;;
    *)
        echo "[bench_agentx] ERROR: AGENTX_CLIENT is '$CLIENT': it is lib or infx" >&2
        exit 1 ;;
esac

# ---- Map Arbor env vars to InferenceX conventions ----
# MODEL is where aiperf loads the tokenizer: AGENTX_TOKENIZER when set; else MODEL_PATH when it is a directory
# here; else MODEL_NAME, a repo id the Hugging Face cache resolves. A path that is not a directory here (the
# server's own path, under a host whose bench runs elsewhere) fails Hugging Face's repo-id check (HFValidationError).
# SERVED_MODEL_NAME is the wire name the server registered (used for --model in requests).
if [ -n "${AGENTX_TOKENIZER:-}" ]; then
    export MODEL="$AGENTX_TOKENIZER"
elif [ -d "$MODEL_PATH" ]; then
    export MODEL="$MODEL_PATH"
else
    export MODEL="$MODEL_NAME"
    echo "[bench_agentx] MODEL_PATH $MODEL_PATH is not a directory here: the tokenizer comes from $MODEL_NAME" >&2
fi
export SERVED_MODEL_NAME="${MODEL_NAME}"
export MODEL_PREFIX="${MODEL_PREFIX:?campaign config must set MODEL_PREFIX}"
export FRAMEWORK="${FRAMEWORK:?campaign config must set FRAMEWORK}"
export PRECISION="${PRECISION:-fp4}"
export TP="${TP:-8}"
export EP_SIZE="${EP_SIZE:-1}"
export DP_ATTENTION="${DP_ATTENTION:-false}"
export CONC="$CONCURRENCY"
export KV_OFFLOADING="${KV_OFFLOADING:-none}"
export KV_OFFLOAD_BACKEND="${KV_OFFLOAD_BACKEND:-}"
export KV_OFFLOAD_BACKEND_METADATA="${KV_OFFLOAD_BACKEND_METADATA:-}"
export TOTAL_CPU_DRAM_GB="${TOTAL_CPU_DRAM_GB:-0}"
export SPEC_DECODING="${SPEC_DECODING:-none}"
export IS_MULTINODE="false"
export PP_SIZE="${PP_SIZE:-1}"
export DCP_SIZE="${DCP_SIZE:-1}"
export PCP_SIZE="${PCP_SIZE:-1}"
export DP_SIZE="${DP_SIZE:-1}"
# GPU_COUNT: the cards of InferenceX's one aggregated worker, which its aggregation divides by per GPU and stops
# without ("Missing required environment variable: GPU_COUNT"). A config that sets it wins; else it is
# TP x PP_SIZE x PCP_SIZE x DP_SIZE, the cards InferenceX's topology counts (DCP and DP attention run inside the TP
# cards, so they add none). DP_SIZE is the number of data-parallel replicas: it must match the launch's own flag
# (SGLang --dp-size, vLLM --data-parallel-size), which nothing here reads. Each size is checked here, before the
# replay: a bad one would stop the aggregation only after it. The value made is said.
for size in TP PP_SIZE PCP_SIZE DP_SIZE ${GPU_COUNT:+GPU_COUNT}; do
    case "${!size}" in
        ''|*[!0-9]*|0*) echo "[bench_agentx] ERROR: $size is '${!size}': it is a whole number above 0" >&2; exit 1 ;;
    esac
done
if [ -z "${GPU_COUNT:-}" ]; then
    GPU_COUNT=$(( TP * PP_SIZE * PCP_SIZE * DP_SIZE ))
    echo "[bench_agentx] GPU_COUNT not set: TP x PP_SIZE x PCP_SIZE x DP_SIZE =" \
        "$TP x $PP_SIZE x $PCP_SIZE x $DP_SIZE = $GPU_COUNT" >&2
fi
export GPU_COUNT
export DISAGG="false"

# Fast mode for profiling runs
if [ "${NUM_PROMPTS:-320}" -le 50 ]; then
    export AIPERF_EXPERIMENTAL_FAST=1
    echo "[bench_agentx] FAST MODE (NUM_PROMPTS=${NUM_PROMPTS})"
else
    export AIPERF_EXPERIMENTAL_FAST="${AIPERF_EXPERIMENTAL_FAST:-0}"
fi
export DURATION="${DURATION:-3600}"

RESULT_DIR="$(dirname "$BENCH_OUTPUT")/agentic_run"
export RESULT_DIR
mkdir -p "$RESULT_DIR"

export RESULT_FILENAME="agg_${MODEL_PREFIX}_${FRAMEWORK}_agentx_conc${CONC}"
export AGENTIC_OUTPUT_DIR="$(dirname "$BENCH_OUTPUT")"
export RUNNER_TYPE="${RUNNER_TYPE:-mi355x}"
export IMAGE="${IMAGE:-unknown}"

export AIPERF_SERVER_URL="http://localhost:${PORT}"
METRIC_PREFIX="${FRAMEWORK}:"
export AIPERF_REQUIRED_SERVER_METRIC_PREFIX="${AIPERF_REQUIRED_SERVER_METRIC_PREFIX:-$METRIC_PREFIX}"
export AIPERF_SERVER_METRICS_URLS="http://localhost:${PORT}/metrics"

export WEKA_LOADER_OVERRIDE="${WEKA_LOADER_OVERRIDE:-semianalysis_cc_traces_weka_062126}"
export SERVED_MODEL_NAME="$MODEL_NAME"
export AIPERF_EXTRA_INPUTS="${AIPERF_EXTRA_INPUTS:-}"

echo "[bench_agentx] PORT=$PORT MODEL=$MODEL CONC=$CONC TP=$TP FRAMEWORK=$FRAMEWORK DURATION=$DURATION"
echo "[bench_agentx] GPU_COUNT=$GPU_COUNT (TP=$TP PP_SIZE=$PP_SIZE PCP_SIZE=$PCP_SIZE DP_SIZE=$DP_SIZE)"
echo "[bench_agentx] RESULT_DIR=$RESULT_DIR RESULT_FILENAME=$RESULT_FILENAME CLIENT=$CLIENT"

if [ "$CLIENT" = lib ]; then
    # ---- Install aiperf, download traces, build command, run ----
    install_agentic_deps
    resolve_trace_source

    build_replay_cmd "$RESULT_DIR"

    # SGLang needs explicit server-metrics endpoint
    if [ "$FRAMEWORK" = "sglang" ]; then
        REPLAY_CMD+=" --server-metrics http://localhost:${PORT}/metrics"
    fi

    run_agentic_replay_and_write_outputs "$RESULT_DIR"
else
    # ---- The infx client: it installs what it needs, fetches the traces, replays and scores ----
    # What it reads beyond the above. Its scoring asks for the offload backend as JSON whenever KV offloading is on;
    # it writes its aggregate to AGENTIC_OUTPUT_DIR (its own checkout when unset), which is set above.
    export EVAL_ONLY="false"
    if [ -n "$KV_OFFLOAD_BACKEND" ] && [ -z "$KV_OFFLOAD_BACKEND_METADATA" ]; then
        export KV_OFFLOAD_BACKEND_METADATA="{\"name\":\"${KV_OFFLOAD_BACKEND}\"}"
    fi
    export AIPERF_DYNAMO_SESSION_TIMEOUT_SECONDS="${AIPERF_DYNAMO_SESSION_TIMEOUT_SECONDS:-0}"
    export AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID="${AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID:-false}"
    export AIPERF_USE_DYNAMO_CONV_AWARE_ROUTING="${AIPERF_USE_DYNAMO_CONV_AWARE_ROUTING:-0}"
    export PYTHONSAFEPATH=1
    export PYTHONDONTWRITEBYTECODE=1
    ( cd "$INFX_HOME" && PYTHONPATH="$INFX_HOME${PYTHONPATH:+:$PYTHONPATH}" python3 -m infx.bench agentic )
fi

# ---- Convert aiperf aggregate → Arbor bench_output.json ----
AGG_JSON="${AGENTIC_OUTPUT_DIR}/${RESULT_FILENAME}.json"

if [ ! -f "$AGG_JSON" ]; then
    echo "[bench_agentx] ERROR: aggregated result not found at $AGG_JSON" >&2
    exit 1
fi

python3 - "$AGG_JSON" "$BENCH_OUTPUT" <<'PYEOF'
import json, sys

agg_path, out_path = sys.argv[1], sys.argv[2]
with open(agg_path) as f:
    agg = json.load(f)

req = agg.get("request_metrics", {})
per_gpu = req.get("throughput", {}).get("per_gpu", {})

output_throughput = per_gpu.get("output_tput_tps", 0.0)
total_throughput  = per_gpu.get("total_tput_tps",  0.0)

result = {
    # The pack's objective: the dashboard's tput/GPU, (input + output tokens) / span / GPUs.
    "total_throughput":            total_throughput,
    "output_throughput":           output_throughput,
    "total_throughput_per_gpu":    total_throughput,
    "conc":                        agg.get("conc", 0),
    "tp":                          agg.get("tp",   0),
    "ep":                          agg.get("ep",   0),
    "scenario_type":               agg.get("scenario_type", "agentic-coding"),
    "spec_decoding":               agg.get("spec_decoding", ""),
    "kv_offloading":               agg.get("kv_offloading", ""),
    "num_requests_successful":     agg.get("num_requests_successful", 0),
    "num_requests_total":          agg.get("num_requests_total", 0),
    "kv_cache_hit_rate":           agg.get("server_metrics", {}).get("cache", {}).get("gpu_cache_hit_rate"),
    "agg_json_path":               agg_path,
    "status": "ok",
}
# Two of the replay's latency figures, when the aggregate has them: reported, never gated.
latency = req.get("latency", {})
for key, block in (("p90_tpot_s", "tpot"), ("p90_ttft_s", "ttft")):
    value = (latency.get(block) or {}).get("p90")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        result[key] = value
# The replay's decode-only interactivity, the aggregate's `intvty` block (tok/s per user between a request's tokens;
# its p90 is 1 / the p90 TPOT), under the block's own name: `intvty_p50` and `intvty_p90`. A host's "P50
# interactivity" is the end-to-end axis below, never these: the keys keep the block's name so that neither is read
# for the other. A campaign names one as its objective by its key, with its direction (arbor/objective.py). An
# aggregate without the block, or with something there that is no block, leaves them out.
intvty = latency.get("intvty")
for pct in ("p50", "p90"):
    value = intvty.get(pct) if isinstance(intvty, dict) else None
    if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0:
        result[f"intvty_{pct}"] = value
# An AgentX host's axis, as the harness publishes it: each request's OSL / E2EL, its p50 and p90 (tok/s per user),
# read as is and never recomputed, as the host reads it. For a campaign whose objective is one of them
# (arbor/objective.py). An aggregate without the block (an older InferenceX) leaves them out.
norm = req.get("latency", {}).get("e2e_norm_intvty", {})
for pct in ("p50", "p90"):
    value = norm.get(pct)
    if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0:
        result[f"e2e_norm_intvty_{pct}"] = value
# The counts the critic weighs (Check 3): the aggregate's total includes the replay's warmup phase, its successes only
# the measured window. The window's own total and the warmup, from the aggregate's accounting, when it has one.
acct = agg.get("request_accounting")
if isinstance(acct, dict):
    profiled, errors = acct.get("records_profiled"), acct.get("records_error_dropped") or 0
    if isinstance(profiled, int) and isinstance(errors, int):
        result["num_requests_measured"] = profiled + errors
    if isinstance(acct.get("records_warmup_dropped"), int):
        result["num_requests_warmup"] = acct["records_warmup_dropped"]

with open(out_path, "w") as f:
    json.dump(result, f, indent=2)

print(f"[bench_agentx] output_throughput={output_throughput:.1f} tok/s/GPU  "
      f"total={total_throughput:.1f} tok/s/GPU  "
      f"requests={result['num_requests_successful']}/{result['num_requests_total']}"
      + (f" (window {result['num_requests_measured']}, warmup {result.get('num_requests_warmup', '?')})"
         if "num_requests_measured" in result else ""))
PYEOF
