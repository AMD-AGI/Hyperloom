#!/bin/bash
# The data the loss mode of bench.sh trains on, prepared once in $HL_ROOT on storage every node mounts: a model's
# tokenizer and two c4/en train shards (both ungated; about 300M tokens, more than one 10-step run reads), tokenized
# with it into the pre-tokenized parquet rows MaxText's grain pipeline reads (Primus's
# tools/convergence_test/prepare_dataset.py --format maxtext). Run inside the training image from the root of the
# Primus checkout, on CPU only:
#   rgpu run -s <session> --gpus 0 -- bash <this directory>/prepare_data.sh
# HL_TOKENIZER_REPO names the Hugging Face repository of the tokenizer (default mistralai/Mixtral-8x7B-v0.1); HL_TOKENIZER
# and HL_DATA are where it and the dataset directory go, as bench.sh reads them; HL_SEQ_LENGTH is the recipe's
# max_target_length (default 4096).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
cd "$HERE/.."
: "${HL_ROOT:?set HL_ROOT to the shared directory the tests mount}"
REPO=${HL_TOKENIZER_REPO:-mistralai/Mixtral-8x7B-v0.1}
NAME=$(basename "$REPO" | tr '[:upper:]' '[:lower:]')
TOKENIZER=${HL_TOKENIZER:-$HL_ROOT/tokenizer/$NAME}
DATA=${HL_DATA:-$HL_ROOT/data/c4_${NAME}_maxtext}
if ls "$DATA"/train-*.parquet > /dev/null 2>&1; then
  echo "already prepared: $DATA"
  exit 0
fi

mkdir -p "$HL_ROOT/data/raw" "$TOKENIZER"
fetch() {  # url file: the image has no curl
  python3 -c 'import shutil, sys, urllib.request
with urllib.request.urlopen(sys.argv[1], timeout=300) as r, open(sys.argv[2], "wb") as f:
    shutil.copyfileobj(r, f)' "$1" "$2"
}
for f in tokenizer.json tokenizer_config.json config.json; do
  [ -s "$TOKENIZER/$f" ] || fetch "https://huggingface.co/$REPO/resolve/main/$f" "$TOKENIZER/$f"
done
for f in special_tokens_map.json generation_config.json tokenizer.model; do  # not every repository has these
  [ -s "$TOKENIZER/$f" ] || fetch "https://huggingface.co/$REPO/resolve/main/$f" "$TOKENIZER/$f" 2>/dev/null || rm -f "$TOKENIZER/$f"
done
for i in 00000 00001; do
  f=$HL_ROOT/data/raw/c4-train.$i-of-01024.json.gz
  [ -s "$f" ] || fetch "https://huggingface.co/datasets/allenai/c4/resolve/main/en/$(basename "$f")" "$f"
done

RAW=$(mktemp -d "${TMPDIR:-/tmp}/hl-c4.XXXXXX")
trap 'rm -rf "$RAW"' EXIT
zcat "$HL_ROOT"/data/raw/c4-train.0000{0,1}-of-01024.json.gz > "$RAW/c4-2shards.jsonl"
export HF_HUB_OFFLINE=1
python3 tools/convergence_test/prepare_dataset.py --format maxtext --tokenizer "$TOKENIZER" \
  --source "$RAW/c4-2shards.jsonl" --text-field text --seq-length "${HL_SEQ_LENGTH:-4096}" \
  --target-tokens 200e6 --valid-tokens 2e6 --num-shards 8 --num-proc "$(nproc)" --out-dir "$DATA"
ls -la "$DATA"
