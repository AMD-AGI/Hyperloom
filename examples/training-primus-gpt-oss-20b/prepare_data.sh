#!/bin/bash
# The data the loss mode of bench.sh trains on, prepared once in $HL_ROOT on storage every node mounts: a model's
# tokenizer and two c4/en train shards (both ungated; about 300M tokens, more than one 10-iteration run reads),
# tokenized into a Megatron dataset. Run inside the training image from the root of the Primus checkout, on CPU only:
#   rgpu run -s <session> --gpus 0 -- bash <this directory>/prepare_data.sh
# HL_TOKENIZER_REPO names the Hugging Face repository of the tokenizer (default openai/gpt-oss-20b); HL_TOKENIZER and
# HL_DATA are where it and the dataset prefix go, as bench.sh reads them; HL_EOS_TOKEN, the end-of-document token of
# a tokenizer that names none.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
cd "$HERE/.."
: "${HL_ROOT:?set HL_ROOT to the shared directory the tests mount}"
REPO=${HL_TOKENIZER_REPO:-openai/gpt-oss-20b}
PREFIX=${HL_DATA:-$HL_ROOT/data/c4_gptoss}
TOKENIZER=${HL_TOKENIZER:-$HL_ROOT/tokenizer/gpt-oss-20b}
if [ -f "${PREFIX}_text_document.idx" ]; then
  echo "already prepared: ${PREFIX}_text_document.{bin,idx}"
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
# A tokenizer that names no end-of-document token (Inkling's) is given HL_EOS_TOKEN as its eos_token: Megatron
# appends it to every document (--append-eod), and the loss mode's runs read the same copy.
if [ -n "${HL_EOS_TOKEN:-}" ]; then
  python3 - "$TOKENIZER/tokenizer_config.json" "$HL_EOS_TOKEN" <<'PY'
import json, sys
path, token = sys.argv[1:]
config = json.load(open(path))
if not config.get("eos_token"):
    config["eos_token"] = token
    json.dump(config, open(path, "w"), indent=1)
PY
fi
for i in 00000 00001; do
  f=$HL_ROOT/data/raw/c4-train.$i-of-01024.json.gz
  [ -s "$f" ] || fetch "https://huggingface.co/datasets/allenai/c4/resolve/main/en/$(basename "$f")" "$f"
done

JSONL=$HL_ROOT/data/raw/c4-2shards.jsonl
[ -s "$JSONL" ] || zcat "$HL_ROOT"/data/raw/c4-train.0000{0,1}-of-01024.json.gz > "$JSONL"
export HF_HUB_OFFLINE=1 PYTHONPATH=$PWD/third_party/Megatron-LM:${PYTHONPATH:-}
python third_party/Megatron-LM/tools/preprocess_data.py \
  --input "$JSONL" --output-prefix "$PREFIX" --json-keys text --append-eod \
  --tokenizer-type HuggingFaceTokenizer --tokenizer-model "$TOKENIZER" \
  --workers "$(nproc)" --log-interval 50000
rm -f "$JSONL"
ls -la "$HL_ROOT/data"
