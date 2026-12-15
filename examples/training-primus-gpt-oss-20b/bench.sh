#!/bin/bash
# One Hyperloom training test of Megatron GPT-OSS-20B BF16 pretraining with Primus, run from the root of a Primus
# checkout this directory is copied into. The modes:
#   HL_MODE=perf     throughput: the recipe as shipped (mock data, forced load balancing), HL_ITERS default 25
#   HL_MODE=loss     loss parity: real data (HL_DATA), its tokenizer, real routing, lr ramp to 3e-4, HL_ITERS default 10
#                    and, through grad_probe.py, the norms of iteration 1's gradients in $RGPU_OUT/grad_norms.json
#   HL_MODE=profile  the perf run for 8 iterations with the torch profiler on iteration 6; the trace lands in
#                    $RGPU_OUT/trace/rank-0.json.gz
#   HL_MODE=kernel_check  the Primus-Turbo tests named by "$@" (paths in the Turbo checkout, pytest selectors) run
#                    against the checkout's Turbo; $RGPU_OUT/junit.xml and a result.json of their outcomes, and with
#                    HL_TIMING=1 the time of every GPU kernel they ran ($RGPU_OUT/kernel_times.json)
#   HL_MODE=run      the script "$1" (in the checkout) with the checkout's Turbo first on PYTHONPATH
#   HL_MODE=memory   Primus's memory projection (simulated, no GPU) of the recipe with the run's overrides, at the run's
#                    nodes with HL_SCALE_ARGS and at HL_TARGET_NODES with HL_TARGET_ARGS: $RGPU_OUT/memory-run.log and
#                    $RGPU_OUT/memory-target.log
#   HL_MODE=projection  Primus's simulated memory and performance projections (no GPU) of every layout the file
#                    HL_PROJECTIONS (in the checkout) lists, one "name|nodes|stage ranks|overrides" a line (the stage
#                    ranks: a pipelined layout's first rank of each stage, whose fullest its memory is, or empty):
#                    $RGPU_OUT/projections/<name>/memory.log and performance.log; HL_PROJECTION_ARGS are the
#                    performance projection's own options (e.g. --gpu-arch mi325x --enable-deepep)
#   HL_MODE=canary   what the cluster gives a run: the checkout's, the root's and HL_ROOT's file systems, whether
#                    HL_ROOT is writable and shared, the GPUs, /tmp's space: $RGPU_OUT/canary.json
#   HL_MODE=smoke    Primus's node_smoke (--tier2-perf) on every node of the run: $RGPU_OUT/preflight/smoke/<host>.json
#   HL_MODE=netcheck Primus's preflight of the inter-node all-reduce and all-to-all (--quick) across the run's nodes:
#                    its Markdown report as $RGPU_OUT/preflight.md, on node 0
#   HL_MODE=gemm_tune  the perf run for HL_ITERS (default 3) iterations with hipBLASLt's runtime tuning on rank 0
#                    (gemm_tuning.py): each GEMM shape it meets is benchmarked once and its winner appended to the table
#                    $HL_ROOT/gemm-tables/$HL_GEMM_TABLE.txt (kept there, so a stopped tuning resumes where it was),
#                    copied to $RGPU_OUT/tuned_gemm.txt; candidate overrides as in perf
# Writes $RGPU_OUT/train.log and $RGPU_OUT/result.json.
#
# Inputs (env):
#   HL_MODE         perf | loss | profile | kernel_check | run | gemm_tune | memory | projection | canary | smoke |
#                   netcheck
#                   (default perf)
#   HL_ROOT         shared directory holding data/ and tokenizer/ (prepare_data.sh), and turbo-builds/ (the builds of a
#                   changed Primus-Turbo csrc); required by the loss mode and by a csrc change
#   HL_GPU_ARCH     the GPU architecture a Primus-Turbo build targets (default gfx942); aiter-builds/ under HL_ROOT keeps
#                   the kernels aiter compiles from a changed third_party/aiter
#   HL_ITERS        iterations (the defaults above)
#   HL_WARMUP       iterations left out of the throughput (default 5)
#   HL_CONFIG       the recipe (default the MI325X GPT-OSS-20B BF16 one)
#   HL_DATA         the loss mode's Megatron dataset prefix (default $HL_ROOT/data/c4_gptoss) and HL_TOKENIZER the
#                   tokenizer it was made with (default $HL_ROOT/tokenizer/gpt-oss-20b); prepare_data.sh writes both
#   HL_LOSS_ARGS    overrides every loss run of the session adds before the candidate's, for a recipe whose real routing
#                   needs more memory than the shipped recipe's forced balancing (e.g. full recompute, which changes no
#                   number the run computes)
#   HL_SCALE_ARGS   overrides every training run of the session adds before the candidate's: the scale it trains at,
#                   e.g. a proxy's --num_layers 12 --global_batch_size 128 (proxy.py)
#   HL_TARGET_NODES, HL_TARGET_ARGS  the memory mode's target: its nodes, and the overrides that make the recipe its
#                   layout (e.g. --global_batch_size 1024)
#   HL_TARGET_STAGE_RANKS  a pipelined target's first rank of each stage (comma-separated): its projection is the
#                   fullest stage's
#   HL_BUILD_DIR    where a changed Primus-Turbo csrc is built (default /tmp: writable in every container)
#   HL_LOCAL_TREE   a node-local directory the checkout is copied to before the run (default /tmp when the checkout is
#                   on a network file system, which many ranks read slowly at once)
#   HL_STALL_SECONDS  how long a training run's log may stay silent before the run is taken as hung (default 1200):
#                   its ranks' stacks are written to train.log and it exits 124
#   HL_CACHE_ROOT   where the compile caches every container and node of the session shares live (default
#                   $HL_ROOT/caches when HL_ROOT is set): Triton's and inductor's, keyed by the image's torch and
#                   Triton, so a new window's first run finds the kernels an earlier one compiled
#   HIPBLASLT_TUNING_CACHE_PATH  with HIPBLASLT_TUNING_MODE=cache, a tuned GEMM table (gemm_tune's) the run's hipBLASLt
#                   calls replay; a relative path is in the checkout
#   "$@"            candidate Primus overrides, e.g. --micro_batch_size 2 --recompute_granularity full; in the
#                   kernel_check mode, the tests to run
set -euo pipefail
# An override list (HL_SCALE_ARGS, ...) is split into words, never globbed: a pipeline layout (Et*3|t*3) or a MoE
# pattern ([0]*2+[1]*64) is one literal word.
words() { local -n into=$1; read -r -a into <<< "${2:-}"; }
HERE=$(cd "$(dirname "$0")" && pwd)
cd "$HERE/.."
# A checkout on a network file system is read slowly by many ranks at once (one cluster's NFS home: 64 ranks took 14 minutes
# to import what one node imports in 15 seconds): it is copied to node-local disk first (HL_LOCAL_TREE, default /tmp
# for such a checkout), and the run continues from that copy.
case "$(stat -f -c %T . 2>/dev/null)" in
  nfs*|lustre|gpfs|cifs|smb*|fuse*) HL_LOCAL_TREE=${HL_LOCAL_TREE:-/tmp} ;;
esac
if [ -n "${HL_LOCAL_TREE:-}" ] && [ -z "${HL_IN_LOCAL_TREE:-}" ]; then
  LOCAL=$HL_LOCAL_TREE/hl-tree-$$
  mkdir -p "$LOCAL"
  tar -C "$PWD" --exclude=./output --exclude=.git -cf - . | tar -C "$LOCAL" -xf -
  trap 'rm -rf "$LOCAL"' EXIT
  HL_IN_LOCAL_TREE=1 HL_ORIGIN_TREE=$PWD bash "$LOCAL/$(basename "$HERE")/$(basename "$0")" "$@"
  exit $?
fi

OUT=${RGPU_OUT:-$PWD/output/hl/$(date +%H%M%S)}
MODE=${HL_MODE:-perf}
WARMUP=${HL_WARMUP:-5}
CONFIG=${HL_CONFIG:-examples/megatron/configs/MI325X/gpt_oss_20B-BF16-pretrain.yaml}
mkdir -p "$OUT"
if [ -n "${HIPBLASLT_TUNING_CACHE_PATH:-}" ] && [ "${HIPBLASLT_TUNING_CACHE_PATH#/}" = "$HIPBLASLT_TUNING_CACHE_PATH" ]; then
  export HIPBLASLT_TUNING_CACHE_PATH=$PWD/$HIPBLASLT_TUNING_CACHE_PATH
fi

# A run on one node takes a free port of its own rather than Primus's fixed 1234, which a process an earlier run left
# behind may still hold (a multi-node run's port comes from rgpu).
MASTER_PORT=${MASTER_PORT:-$(python3 -c 'import socket; s = socket.socket(); s.bind(("", 0)); print(s.getsockname()[1])')}
export MASTER_PORT
export PRIMUS_EXP_NAME=${PRIMUS_EXP_NAME:-hl_${RGPU_RUN_ID:-local}}
export PRIMUS_WORKSPACE=${PRIMUS_WORKSPACE:-$OUT/primus}
export HF_HUB_OFFLINE=1

# Primus-Turbo's compiled kernels: the image's build, unless the checkout's csrc differs from the source the image built
# (compared over the files the checkout holds: the image's build left hipified copies beside them). Then the checkout's
# csrc is built once per content and kept in $HL_ROOT/turbo-builds for every container and node; each container builds
# in one stable tree, so ninja recompiles only what changed since its last build.
TURBO_IMAGE_SRC=/workspace/Primus-Turbo
TURBO_CSRC=$PWD/third_party/Primus-Turbo/csrc
tree_hash() {  # the hash of the files under $2 that the checkout's tree $1 holds
  (cd "$1" && find . -type f | LC_ALL=C sort) | (cd "$2" && xargs sha1sum 2>&1) | sha1sum | cut -c1-16
}
TURBO_BUILD=""
if [ -d "$TURBO_CSRC" ]; then
  WANT=$(tree_hash "$TURBO_CSRC" "$TURBO_CSRC")
  if [ "$WANT" != "$(tree_hash "$TURBO_CSRC" "$TURBO_IMAGE_SRC/csrc")" ]; then
    TURBO_BUILD=${HL_ROOT:?the shared directory keeps the Primus-Turbo builds}/turbo-builds/$WANT
    if [ ! -f "$TURBO_BUILD/done" ]; then
      # Built where any container can write: a cluster whose containers' root is read-only (apptainer without a
      # writable layer) has /tmp from the host.
      WORK=${HL_BUILD_DIR:-/tmp}/hl-turbo-build
      [ -d "$WORK" ] || cp -a "$TURBO_IMAGE_SRC" "$WORK"
      (cd "$TURBO_CSRC" && find . -type f) | while read -r f; do
        cmp -s "$TURBO_CSRC/$f" "$WORK/csrc/$f" || { mkdir -p "$(dirname "$WORK/csrc/$f")"; cp "$TURBO_CSRC/$f" "$WORK/csrc/$f"; }
      done
      echo "building Primus-Turbo's csrc $WANT in $WORK"
      if ! (cd "$WORK" && GPU_ARCHS=${HL_GPU_ARCH:-gfx942} MAX_JOBS=${HL_BUILD_JOBS:-128} \
            python3 setup.py build_ext --inplace) > "$OUT/turbo_build.log" 2>&1; then
        grep -E "error:|Error" "$OUT/turbo_build.log" | tail -20
        echo "Primus-Turbo build failed: $(grep -m1 'error:' "$OUT/turbo_build.log" || echo 'see turbo_build.log')" >&2
        exit 1
      fi
      mkdir -p "$TURBO_BUILD.tmp.$$"
      # The newest _C: the build tree also holds the image's own, from its first build.
      cp "$(find "$WORK/build" -name '_C*.so' -path '*primus_turbo/pytorch/*' -printf '%T@ %p\n' | sort -n | tail -1 | cut -d' ' -f2-)" \
        "$TURBO_BUILD.tmp.$$/"
      cp "$WORK/primus_turbo/lib/libprimus_turbo_kernels.so" "$TURBO_BUILD.tmp.$$/"
      touch "$TURBO_BUILD.tmp.$$/done"
      mv -T "$TURBO_BUILD.tmp.$$" "$TURBO_BUILD" 2>/dev/null || rm -rf "$TURBO_BUILD.tmp.$$"
    fi
  fi
fi

# The run imports primus_turbo from this checkout: a copy of the installed package (its compiled libraries) with
# third_party/Primus-Turbo/primus_turbo (Python, Triton and FlyDSL sources) laid over it, first on PYTHONPATH. The
# checkout is at the commit the image built its package from, so an unpatched run imports the installed code.
# primus-cli puts site-packages ahead of the PYTHONPATH it is started with; an --env file is sourced after that, so
# the overlay is prepended there.
TURBO=$PWD/third_party/Primus-Turbo/primus_turbo
INSTALLED=$(python3 -c 'import importlib.util; print(importlib.util.find_spec("primus_turbo").submodule_search_locations[0])')
OVERLAY=$(mktemp -d "${TMPDIR:-/tmp}/hl-turbo.XXXXXX")
trap 'rm -rf "$OVERLAY"' EXIT
cp -r "$INSTALLED" "$OVERLAY/primus_turbo"
cp -r "$TURBO/." "$OVERLAY/primus_turbo/"
if [ -n "$TURBO_BUILD" ]; then
  cp "$TURBO_BUILD"/_C*.so "$OVERLAY/primus_turbo/pytorch/"
  cp "$TURBO_BUILD/libprimus_turbo_kernels.so" "$OVERLAY/primus_turbo/lib/"
  echo "Primus-Turbo's compiled kernels: the build of csrc $(basename "$TURBO_BUILD")"
fi
echo "export PYTHONPATH=\"$OVERLAY\${PYTHONPATH:+:\$PYTHONPATH}\"" > "$OVERLAY/turbo.env"

# FlyDSL's caches take file locks, which a network home's lock service can hold forever (one cluster's NFS home: every rank
# waited in Primus-Turbo's autotuner lock at import): they live on the node, under /tmp.
echo "export FLYDSL_AUTOTUNE_CACHE_DIR=/tmp/hl-flydsl/autotune FLYDSL_RUNTIME_CACHE_DIR=/tmp/hl-flydsl/runtime" \
  >> "$OVERLAY/turbo.env"

# Compile caches on shared storage: both key their entries by the kernel's source and options, so one directory per
# image (its torch and Triton) serves every tree.
CACHE_ROOT=${HL_CACHE_ROOT:-${HL_ROOT:+$HL_ROOT/caches}}
if [ -n "$CACHE_ROOT" ]; then
  CACHE_KEY=$(python3 -c 'import torch, triton; print(torch.__version__, triton.__version__)' 2>/dev/null | sha1sum | cut -c1-12)
  CACHES=$CACHE_ROOT/$CACHE_KEY
  mkdir -p "$CACHES/triton" "$CACHES/inductor"
  echo "export TRITON_CACHE_DIR=$CACHES/triton TORCHINDUCTOR_CACHE_DIR=$CACHES/inductor" >> "$OVERLAY/turbo.env"
fi

# FlyDSL's node-local caches start from what earlier runs of any node kept in $CACHES/flydsl, and give it what this
# run built when it ends (saved below): Inkling's stage proxy took 106 s to its first step with Turbo's FlyDSL GEMMs on
# a node that had not built them, 22 s on one that had. Each file is written beside its place and renamed into it, so
# no reader sees a part of one and no lock is taken on the shared file system.
keep_new() {
  [ -d "$1" ] || return 0
  (cd "$1" && find . -type f ! -name '*.lock' -print0) | while IFS= read -r -d '' file; do
    [ -e "$2/$file" ] && continue
    mkdir -p "$2/$(dirname "$file")" && cp "$1/$file" "$2/$file.$$" && mv "$2/$file.$$" "$2/$file"
  done
}
if [ -n "${CACHES:-}" ]; then keep_new "$CACHES/flydsl" /tmp/hl-flydsl; fi

# aiter (its Python, and the C++ and CK sources it compiles its kernels from at run time): the installed package,
# unless the checkout's third_party/aiter differs from it; then a copy with the checkout's files laid over it, beside
# primus_turbo in the overlay, whose kernels aiter compiles into $HL_ROOT/aiter-builds/<content> once for every
# container and node (aiter compiles what its JIT directory lacks).
AITER_SRC=$PWD/third_party/aiter
SITE=$(python3 -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
if [ -d "$AITER_SRC" ]; then
  AITER_WANT=$(tree_hash "$AITER_SRC" "$AITER_SRC")
  if [ "$AITER_WANT" != "$(tree_hash "$AITER_SRC" "$SITE")" ]; then
    cp -r "$SITE/aiter" "$SITE/aiter_meta" "$OVERLAY/"
    cp -r "$AITER_SRC/." "$OVERLAY/"
    AITER_JIT=${HL_ROOT:?the shared directory keeps the aiter builds}/aiter-builds/$AITER_WANT
    mkdir -p "$AITER_JIT"
    export AITER_JIT_DIR=$AITER_JIT
    echo "export AITER_JIT_DIR=$AITER_JIT" >> "$OVERLAY/turbo.env"
    echo "aiter: the checkout's, its kernels compiled into $AITER_JIT"
  fi
fi

if [ "$MODE" = kernel_check ]; then
  # The tests run from a copy of Turbo's tests beside the overlaid package: pytest puts the directory holding the
  # tests package first on sys.path, so primus_turbo is the overlay (with the installed build's libraries), never the
  # checkout's source tree, which has none.
  [ $# -gt 0 ] || { echo "the kernel_check mode takes the Primus-Turbo tests to run" >&2; exit 2; }
  cp -r "$PWD/third_party/Primus-Turbo/tests" "$OVERLAY/tests"
  TIMING=()
  if [ "${HL_TIMING:-}" = 1 ]; then
    # The timed run follows an untimed one: the first run of a test compiles and autotunes its kernels (inductor and
    # Triton benchmark each candidate kernel many times), which would swamp the kernels' own time.
    (cd "$OVERLAY" && python3 -m pytest -p no:cacheprovider -q "$@") > "$OUT/warmup.log" 2>&1 || true
    cp "$HERE/kernel_timing.py" "$OVERLAY/"
    export HL_KERNEL_TRACE=$OUT/kernel_trace.json
    TIMING=(-p kernel_timing)
  fi
  (cd "$OVERLAY" && python3 -m pytest -p no:cacheprovider "${TIMING[@]}" -q --junitxml "$OUT/junit.xml" "$@") > "$OUT/train.log" 2>&1 || true
  if [ "${HL_TIMING:-}" = 1 ]; then
    python3 "$HERE/parse_log.py" kernels "$HL_KERNEL_TRACE" --out "$OUT/kernel_times.json" && rm -f "$HL_KERNEL_TRACE"
  fi
  exec python3 "$HERE/parse_log.py" junit "$OUT/junit.xml" --out "$OUT/result.json"
fi
# Primus's projections run in one process, as rank 0 of the layout NNODES names: they simulate the other ranks.
# With STAGE_RANKS (comma-separated), the memory projection is the fullest of those ranks' pipeline stages
# (memory_stages.py).
project() {  # kind nodes log args...: kind memory or performance
  local kind=$1 nodes=$2 log=$3; shift 3
  local main=(primus/cli/main.py)
  if [ -n "${STAGE_RANKS:-}" ]; then main=("$HERE/memory_stages.py" "$STAGE_RANKS"); fi
  # Installed beside the image's packages, not into them: a container's root may be read-only.
  PYTHONPATH=/tmp/hl-pylib python3 -c 'import origami' 2>/dev/null \
    || pip install -q --no-deps --target /tmp/hl-pylib "${HL_ROOT:?}"/wheels/origami-*/*.whl > /dev/null
  PYTHONPATH=$PWD:$PWD/third_party/Megatron-LM:/tmp/hl-pylib RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 GPUS_PER_NODE=8 NNODES=$nodes \
    MASTER_ADDR=127.0.0.1 MASTER_PORT=$((29500 + RANDOM % 1000)) \
    python3 "${main[@]}" projection "$kind" --config "$CONFIG" "$@" > "$log" 2>&1
}
if [ "$MODE" = projection ]; then
  while IFS='|' read -r name nodes ranks overrides; do
    [ -n "$name" ] || continue
    mkdir -p "$OUT/projections/$name"
    words layout "$overrides"
    words projection "${HL_PROJECTION_ARGS:-}"
    STAGE_RANKS=$ranks project memory "$nodes" "$OUT/projections/$name/memory.log" --memory-mode simulate "${layout[@]}" \
      || true
    project performance "$nodes" "$OUT/projections/$name/performance.log" --profiling-mode simulate \
      --target-nodes "$nodes" "${projection[@]}" "${layout[@]}" || true
  done < "${HL_PROJECTIONS:?the projection mode projects the layouts HL_PROJECTIONS lists}"
  echo '{"completed": true}' > "$OUT/result.json"
  exit 0
fi
if [ "$MODE" = memory ]; then
  words scale "${HL_SCALE_ARGS:-}"
  words target "${HL_TARGET_ARGS:-}"
  project memory "${NNODES:-1}" "$OUT/memory-run.log" --memory-mode simulate "${scale[@]}" "$@"
  STAGE_RANKS=${HL_TARGET_STAGE_RANKS:-} \
    project memory "${HL_TARGET_NODES:?the memory mode projects to HL_TARGET_NODES}" "$OUT/memory-target.log" \
    --memory-mode simulate "${target[@]}" "$@"
  grep -q "Projected Total Memory" "$OUT/memory-run.log" && grep -q "Projected Total Memory" "$OUT/memory-target.log" \
    || { tail -20 "$OUT/memory-run.log" "$OUT/memory-target.log" >&2; exit 1; }
  echo '{"completed": true}' > "$OUT/result.json"
  exit 0
fi
if [ "$MODE" = canary ]; then
  # What the cluster gives a run, before a campaign trusts it: the file systems the checkout, the root and HL_ROOT sit
  # on, whether HL_ROOT is writable and shared (the markers earlier canary runs left there are visible), the GPUs,
  # and /tmp's free space.
  MARKERS=${HL_ROOT:?the canary checks the shared directory}/canary
  mkdir -p "$MARKERS" 2>/dev/null || true
  SEEN=$(ls "$MARKERS" 2>/dev/null | tr '\n' ' ')
  WRITABLE=false
  MARKER=${RGPU_RUN_ID:-local-$$}-$(hostname)
  echo "$(date -u +%FT%TZ)" > "$MARKERS/$MARKER" 2>/dev/null && WRITABLE=true
  python3 - "$OUT/canary.json" "$SEEN" "$WRITABLE" "$(stat -f -c %T "${HL_ORIGIN_TREE:-$PWD}")" "$(stat -f -c %T /)" \
    "$(stat -f -c %T "$HL_ROOT" 2>/dev/null || echo missing)" "$(df -BG --output=avail /tmp | tail -1 | tr -dc 0-9)" \
    "$MARKER" <<'PY'
import json, socket, sys
import torch
out, seen, writable, tree_fs, root_fs, shared_fs, tmp_gb, marker = sys.argv[1:]
json.dump({"host": socket.gethostname(), "marker": marker, "markers_seen": seen.split(),
           "shared_writable": writable == "true",
           "checkout_fs": tree_fs, "root_fs": root_fs, "shared_fs": shared_fs, "tmp_free_gb": int(tmp_gb or 0),
           "gpus": torch.cuda.device_count()}, open(out, "w"), indent=1)
PY
  echo '{"completed": true}' > "$OUT/result.json"
  exit 0
fi
if [ "$MODE" = smoke ]; then
  ./primus-cli direct -- node_smoke --tier2-perf --dump-path "$OUT/preflight" > "$OUT/train.log" 2>&1 || true
  ls "$OUT"/preflight/smoke/*.json > /dev/null 2>&1 || { tail -20 "$OUT/train.log" >&2; exit 1; }
  echo '{"completed": true}' > "$OUT/result.json"
  exit 0
fi
if [ "$MODE" = netcheck ]; then
  ./primus-cli direct -- preflight --tests inter-allreduce,inter-alltoall --quick --dump-path "$OUT/preflight" \
    > "$OUT/train.log" 2>&1 || { tail -20 "$OUT/train.log" >&2; exit 1; }
  REPORT=$(find "$OUT/preflight" -name '*_perf.md' 2>/dev/null | head -1 || true)
  if [ -n "$REPORT" ]; then cp "$REPORT" "$OUT/preflight.md"; fi
  echo '{"completed": true}' > "$OUT/result.json"
  exit 0
fi
if [ "$MODE" = run ]; then
  [ $# -eq 1 ] || { echo "the run mode takes the script to run" >&2; exit 2; }
  # shellcheck source=/dev/null
  source "$OVERLAY/turbo.env"
  bash "$1"
  exit $?
fi

LAUNCH_ARGS=(--log_file "$OUT/train.log" --env "$OVERLAY/turbo.env")
case "$MODE" in
  perf)
    ITERS=${HL_ITERS:-25}
    MODE_ARGS=()
    ;;
  loss)
    ITERS=${HL_ITERS:-10}
    DATA=${HL_DATA:-$HL_ROOT/data/c4_gptoss}_text_document
    [ -f "$DATA.bin" ] && [ -f "$DATA.idx" ] || { echo "missing dataset $DATA.{bin,idx}" >&2; exit 2; }
    # A 10-iteration warmup inside a 1000-iteration schedule: lr 3e-4 with the recipe's 2-iteration warmup spikes at
    # iteration 3 and makes the run chaotic, so legitimate tiny numeric differences diverge by ~1.1 in loss.
    # grad_probe.py runs Primus's entry point and writes the norms of iteration 1's gradients.
    export HL_GRAD_NORMS=$OUT/grad_norms.json
    LAUNCH_ARGS+=(--script "$HERE/grad_probe.py")
    MODE_ARGS=(--lr 3.0e-4 --lr_warmup_iters 10 --lr_decay_iters 1000
               --moe_router_force_load_balancing false --mock_data false
               --train_data_path "$DATA"
               --tokenizer_type HuggingFaceTokenizer --tokenizer_model "${HL_TOKENIZER:-$HL_ROOT/tokenizer/gpt-oss-20b}")
    words loss "${HL_LOSS_ARGS:-}"
    MODE_ARGS+=("${loss[@]}")
    ;;
  profile)
    ITERS=${HL_ITERS:-8}
    MODE_ARGS=(--profile true --use_pytorch_profiler true --profile_step_start 6 --profile_step_end 7
               --disable_tensorboard false --tensorboard_dir "$OUT/primus/tb")
    ;;
  gemm_tune)
    ITERS=${HL_ITERS:-3}
    # The searches run inside the first iteration, rank 0's GEMMs waiting on each, and the other ranks wait for rank 0
    # at their next collective: far longer than the default timeout of a collective, and than the five minutes after
    # which a DeepEP kernel waiting for its peers aborts, so the run dispatches its tokens with Megatron's all-to-all
    # (the GEMMs hipBLASLt tunes are the same).
    mkdir -p "${HL_ROOT:?the shared directory keeps the GEMM tables}/gemm-tables"
    export HL_GEMM_TABLE=$HL_ROOT/gemm-tables/${HL_GEMM_TABLE:?name the GEMM table to tune into}.txt
    export HIPBLASLT_TUNING_COLD_ITERS=${HIPBLASLT_TUNING_COLD_ITERS:-20} HIPBLASLT_TUNING_HOT_ITERS=${HIPBLASLT_TUNING_HOT_ITERS:-50}
    export HIPBLASLT_TUNING_BUDGET_MS_PER_SHAPE=${HIPBLASLT_TUNING_BUDGET_MS_PER_SHAPE:-120000}
    LAUNCH_ARGS+=(--script "$HERE/gemm_tuning.py")
    MODE_ARGS=(--distributed_timeout_minutes 120 --use_turbo_deepep false --turbo_sync_free_moe_stage 0)
    ;;
  *) echo "HL_MODE must be perf, loss, profile, kernel_check, run, gemm_tune, memory, projection, smoke or netcheck, got $MODE" >&2; exit 2 ;;
esac
# The profiler runs only in the profile mode: a recipe that profiles some steps (the MI355X GPT-OSS-120B one does)
# would otherwise slow the steps it measures and write a trace on every run.
if [ "$MODE" != profile ]; then MODE_ARGS+=(--profile false); fi
# A run shorter than the recipe's learning-rate warm-up fails Megatron's check that the warm-up ends before the decay
# (which defaults to the run's iterations). The schedule's length does not change a step's time; the loss mode sets
# its own.
if [ "$MODE" != loss ]; then MODE_ARGS+=(--lr_decay_iters 1000000); fi
words scale "${HL_SCALE_ARGS:-}"
MODE_ARGS=("${scale[@]}" "${MODE_ARGS[@]}")

# A run whose log stays silent for HL_STALL_SECONDS (default 20 minutes) is hung: every rank is sent SIGABRT, on
# which Python's fault handler writes each thread's stack to the log, and the run exits 124, as a timeout does.
echo "export PYTHONFAULTHANDLER=1" >> "$OVERLAY/turbo.env"
TRAINED=0
./primus-cli direct "${LAUNCH_ARGS[@]}" -- train pretrain --config "$CONFIG" \
  --train_iters "$ITERS" "${MODE_ARGS[@]}" "$@" &
RUN=$!
STALL=${HL_STALL_SECONDS:-1200}
# Only the node that logs the iterations can tell a hung run from a quiet one: the last (the only one, on one node).
# Its ranks' abort ends the others' through their collectives.
if [ "${NNODES:-1}" -gt 1 ] && [ "${NODE_RANK:-0}" -ne $((NNODES - 1)) ]; then STALL=; fi
while [ -n "$STALL" ] && kill -0 "$RUN" 2>/dev/null; do
  sleep 30
  [ -f "$OUT/train.log" ] || continue
  SILENT=$(( $(date +%s) - $(stat -c %Y "$OUT/train.log") ))
  if [ "$SILENT" -gt "$STALL" ]; then
    echo "stalled: train.log silent for ${SILENT}s; dumping every rank's stack" | tee -a "$OUT/train.log" >&2
    pkill -ABRT -f "primus/cli/main.py" || true
    sleep 60
    kill "$RUN" 2>/dev/null || true
    touch "$OUT/stalled"
    break
  fi
done
wait "$RUN" || { TRAINED=$?; echo "primus-cli exit $TRAINED" >&2; }
if [ -n "${CACHES:-}" ]; then keep_new /tmp/hl-flydsl "$CACHES/flydsl" || true; fi
if [ -f "$OUT/stalled" ]; then exit 124; fi
# A multi-node run (NNODES, NODE_RANK) logs its iterations on the last rank, on the last node: the other nodes report
# only whether their part of the training ended well.
if [ "${NNODES:-1}" -gt 1 ] && [ "${NODE_RANK:-0}" -ne $((NNODES - 1)) ]; then
  echo "node ${NODE_RANK} of ${NNODES}: training exit ${TRAINED}; node $((NNODES - 1)) reads the iterations"
  exit "$TRAINED"
fi
if [ "$MODE" = profile ]; then
  mkdir -p "$OUT/trace"
  # Megatron writes torch_profile/rank-0.json.gz; Primus patches the profiler to write <exp>-rank[0].<id>.pt.trace.json.gz
  TRACE=$(find "$OUT/primus" \( -path '*torch_profile/rank-0.json.gz' -o -name '*-rank\[0\].*.pt.trace.json.gz' \) | head -1)
  if [ -n "$TRACE" ]; then mv "$TRACE" "$OUT/trace/rank-0.json.gz"; fi
fi
if [ "$MODE" = gemm_tune ] && [ -f "$HL_GEMM_TABLE" ]; then cp "$HL_GEMM_TABLE" "$OUT/tuned_gemm.txt"; fi

# Exits non-zero when the run did not reach its last iteration, which fails the candidate.
PARSE=(parse "$OUT/train.log" --out "$OUT/result.json" --warmup "$WARMUP")
if [ "$MODE" = loss ]; then PARSE+=(--grad-norms "$HL_GRAD_NORMS"); fi
python3 "$HERE/parse_log.py" "${PARSE[@]}"
