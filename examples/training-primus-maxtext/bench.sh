#!/bin/bash
# One Hyperloom training test of a MaxText (JAX) pretraining recipe with Primus, run from the root of a Primus checkout
# this directory is copied into, in a rocm/jax-training image. The modes:
#   HL_MODE=perf     throughput: the recipe as shipped (synthetic data), HL_ITERS steps (default 30); the median
#                    tokens/s/device of the steps from HL_WARMUP on
#   HL_MODE=loss     loss parity: real data (HL_DATA, pre-tokenized), its tokenizer, lr ramp to 3e-4, HL_ITERS default
#                    10, and, through grad_probe.py, the norms of step 0's gradients in $RGPU_OUT/grad_norms.json
#   HL_MODE=profile  the perf run for 12 steps with the JAX profiler on step 10; the xplane trace lands in
#                    $RGPU_OUT/trace/rank-0.xplane.pb
#   HL_MODE=kernel_check  the Primus-Turbo tests named by "$@" (paths in the Turbo checkout, pytest selectors) run
#                    against the checkout's Turbo; $RGPU_OUT/junit.xml and a result.json of their outcomes, and with
#                    HL_TIMING=1 the time of every GPU kernel they ran ($RGPU_OUT/kernel_times.json)
#   HL_MODE=run      the script "$1" (in the checkout) with the checkout's Turbo and MaxText first on PYTHONPATH
# Writes $RGPU_OUT/train.log and $RGPU_OUT/result.json.
#
# Inputs (env):
#   HL_MODE         perf | loss | profile | kernel_check | run (default perf)
#   HL_ROOT         shared directory holding data/ and tokenizer/ (prepare_data.sh), and turbo-builds/ (the builds of a
#                   changed Primus-Turbo csrc); required by the loss mode and by a csrc change
#   HL_GPU_ARCH     the GPU architecture a Primus-Turbo build targets (default gfx950)
#   HL_ITERS        steps (the defaults above)
#   HL_WARMUP       steps left out of the throughput (default 10: XLA compiles in step 0 and the steps after it settle)
#   HL_CONFIG       the recipe (default the MI355X Mixtral 8x7B BF16 one)
#   HL_DATA         the loss mode's directory of pre-tokenized parquet rows (default $HL_ROOT/data/c4_mixtral-8x7b-v0.1_maxtext)
#                   and HL_TOKENIZER the tokenizer they were made with (default $HL_ROOT/tokenizer/mixtral-8x7b-v0.1);
#                   prepare_data.sh writes both
#   HL_LOSS_ARGS    overrides every loss run of the session adds before the candidate's
#   "$@"            candidate Primus overrides, e.g. --remat_policy full --ici_fsdp_parallelism 8; in the kernel_check
#                   mode, the tests to run
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
cd "$HERE/.."

OUT=${RGPU_OUT:-$PWD/output/hl/$(date +%H%M%S)}
MODE=${HL_MODE:-perf}
WARMUP=${HL_WARMUP:-10}
CONFIG=${HL_CONFIG:-examples/maxtext/configs/MI355X/mixtral_8x7B-bf16-pretrain.yaml}
mkdir -p "$OUT"

export PRIMUS_EXP_NAME=${PRIMUS_EXP_NAME:-hl_${RGPU_RUN_ID:-local}}
export PRIMUS_WORKSPACE=${PRIMUS_WORKSPACE:-$OUT/primus}
export HF_HUB_OFFLINE=1
# MaxText runs from the checkout's third_party/maxtext (Primus puts its src first on sys.path), at the commit the image
# installed its own from, so an unpatched run runs the installed code.
export MAXTEXT_PATH=$PWD/third_party/maxtext

# Primus-Turbo's compiled kernels: the image's build, unless the checkout's csrc differs from the source the image built.
# Then the checkout's csrc is built once per content and kept in $HL_ROOT/turbo-builds for every container and node;
# each container builds in one stable tree, so ninja recompiles only what changed since its last build.
TURBO_IMAGE_SRC=/workspace/Primus-Turbo
TURBO_CSRC=$PWD/third_party/Primus-Turbo/csrc
tree_hash() {  # the hash of the files under $2 that the checkout's tree $1 holds
  (cd "$1" && find . -type f | LC_ALL=C sort) | (cd "$2" && xargs sha1sum 2>&1) | sha1sum | cut -c1-16
}
TURBO_BUILD=""
if [ -d "$TURBO_CSRC" ]; then
  WANT=$(tree_hash "$TURBO_CSRC" "$TURBO_CSRC")
  if [ "$WANT" != "$(tree_hash "$TURBO_CSRC" "$TURBO_IMAGE_SRC/csrc")" ]; then
    TURBO_BUILD=${HL_ROOT:?the shared directory keeps the Primus-Turbo builds}/turbo-builds/jax-$WANT
    if [ ! -f "$TURBO_BUILD/done" ]; then
      WORK=/workspace/hl-turbo-build
      [ -d "$WORK" ] || cp -r "$TURBO_IMAGE_SRC" "$WORK"
      (cd "$TURBO_CSRC" && find . -type f) | while read -r f; do
        cmp -s "$TURBO_CSRC/$f" "$WORK/csrc/$f" || { mkdir -p "$(dirname "$WORK/csrc/$f")"; cp "$TURBO_CSRC/$f" "$WORK/csrc/$f"; }
      done
      echo "building Primus-Turbo's csrc $WANT in $WORK"
      if ! (cd "$WORK" && PRIMUS_TURBO_FRAMEWORK=JAX GPU_ARCHS=${HL_GPU_ARCH:-gfx950} MAX_JOBS=${HL_BUILD_JOBS:-128} \
            python3 setup.py build_ext --inplace) > "$OUT/turbo_build.log" 2>&1; then
        grep -E "error:|Error" "$OUT/turbo_build.log" | tail -20
        echo "Primus-Turbo build failed: $(grep -m1 'error:' "$OUT/turbo_build.log" || echo 'see turbo_build.log')" >&2
        exit 1
      fi
      mkdir -p "$TURBO_BUILD.tmp.$$"
      cp "$WORK"/primus_turbo/jax/_C*.so "$WORK/primus_turbo/lib/libprimus_turbo_kernels.so" "$TURBO_BUILD.tmp.$$/"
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
  cp "$TURBO_BUILD"/_C*.so "$OVERLAY/primus_turbo/jax/"
  cp "$TURBO_BUILD/libprimus_turbo_kernels.so" "$OVERLAY/primus_turbo/lib/"
  echo "Primus-Turbo's compiled kernels: the build of csrc $(basename "$TURBO_BUILD")"
fi
echo "export PYTHONPATH=\"$OVERLAY:$MAXTEXT_PATH/src\${PYTHONPATH:+:\$PYTHONPATH}\"" > "$OVERLAY/turbo.env"
echo "export MAXTEXT_PATH=$MAXTEXT_PATH" >> "$OVERLAY/turbo.env"

if [ "$MODE" = kernel_check ]; then
  # The tests run from a copy of Turbo's tests beside the overlaid package: pytest puts the directory holding the
  # tests package first on sys.path, so primus_turbo is the overlay (with the installed build's libraries), never the
  # checkout's source tree, which has none.
  [ $# -gt 0 ] || { echo "the kernel_check mode takes the Primus-Turbo tests to run" >&2; exit 2; }
  cp -r "$PWD/third_party/Primus-Turbo/tests" "$OVERLAY/tests"
  # shellcheck source=/dev/null
  source "$OVERLAY/turbo.env"
  TIMING=()
  if [ "${HL_TIMING:-}" = 1 ]; then
    # The timed run follows an untimed one: the first run of a test compiles its kernels (XLA, and Turbo's FlyDSL and
    # Triton kernels), which would swamp the kernels' own time.
    (cd "$OVERLAY" && python3 -m pytest -p no:cacheprovider -q "$@") > "$OUT/warmup.log" 2>&1 || true
    cp "$HERE/kernel_timing.py" "$OVERLAY/"
    export HL_KERNEL_TRACE=$OUT/kernel_trace
    TIMING=(-p kernel_timing)
  fi
  (cd "$OVERLAY" && python3 -m pytest -p no:cacheprovider "${TIMING[@]}" -q --junitxml "$OUT/junit.xml" "$@") > "$OUT/train.log" 2>&1 || true
  if [ "${HL_TIMING:-}" = 1 ]; then
    python3 "$HERE/parse_log.py" kernels "$HL_KERNEL_TRACE" --out "$OUT/kernel_times.json" && rm -rf "$HL_KERNEL_TRACE"
  fi
  exec python3 "$HERE/parse_log.py" junit "$OUT/junit.xml" --out "$OUT/result.json"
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
    ITERS=${HL_ITERS:-30}
    MODE_ARGS=()
    ;;
  loss)
    ITERS=${HL_ITERS:-10}
    DATA=${HL_DATA:-$HL_ROOT/data/c4_mixtral-8x7b-v0.1_maxtext}
    ls "$DATA"/train-*.parquet > /dev/null 2>&1 || { echo "missing dataset $DATA/train-*.parquet" >&2; exit 2; }
    # A 10-step warmup inside a 1000-step schedule, as the Megatron bench's loss mode: the recipe's own schedule
    # (MaxText's default 3e-5 with no warmup) barely moves the loss in 10 steps.
    # grad_probe.py runs Primus's entry point and writes the norms of step 0's gradients.
    export HL_GRAD_NORMS=$OUT/grad_norms.json
    LAUNCH_ARGS+=(--script "$HERE/grad_probe.py")
    MODE_ARGS=(--learning_rate 3.0e-4 --warmup_steps_fraction 0.01 --learning_rate_schedule_steps 1000
               --dataset_type grain --grain_file_type parquet --grain_train_files "$DATA/train-*.parquet"
               --train_data_columns "['tokens']" --tokenize_train_data false --grain_worker_count 1
               --tokenizer_type huggingface --tokenizer_path "${HL_TOKENIZER:-$HL_ROOT/tokenizer/mixtral-8x7b-v0.1}")
    # shellcheck disable=SC2206
    MODE_ARGS+=(${HL_LOSS_ARGS:-})
    ;;
  profile)
    ITERS=${HL_ITERS:-12}
    # MaxText writes the trace under <base_output_directory>/<run_name>/tensorboard/plugins/profile/<time>/, and
    # expects the directory to exist.
    mkdir -p "$OUT/maxtext"
    MODE_ARGS=(--profiler xplane --skip_first_n_steps_for_profiler 10 --profiler_steps 1
               --base_output_directory "$OUT/maxtext")
    ;;
  *) echo "HL_MODE must be perf, loss, profile, kernel_check or run, got $MODE" >&2; exit 2 ;;
esac

# MaxText's metrics file holds every step's loss at full precision, which the log rounds.
./primus-cli direct "${LAUNCH_ARGS[@]}" -- train pretrain --config "$CONFIG" \
  --steps "$ITERS" --metrics_file "$OUT/metrics.jsonl" "${MODE_ARGS[@]}" "$@" || echo "primus-cli exit $?" >&2
if [ "$MODE" = profile ]; then
  mkdir -p "$OUT/trace"
  TRACE=$(find "$OUT/maxtext" -name '*.xplane.pb' 2>/dev/null | head -1 || true)
  if [ -n "$TRACE" ]; then mv "$TRACE" "$OUT/trace/rank-0.xplane.pb"; fi
  rm -rf "$OUT/maxtext"
fi

# Exits non-zero when the run did not reach its last step, which fails the candidate.
PARSE=(parse "$OUT/train.log" --out "$OUT/result.json" --warmup "$WARMUP" --steps "$ITERS" --metrics "$OUT/metrics.jsonl")
if [ "$MODE" = loss ]; then PARSE+=(--grad-norms "$HL_GRAD_NORMS"); fi
python3 "$HERE/parse_log.py" "${PARSE[@]}"
