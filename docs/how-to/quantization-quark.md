---
myst:
    html_meta:
        "description": "Quantize a model with AMD Quark using hyperloom quantize, then optimize the quantized model with hyperloom run. Covers the two commands, the JSON summary, and the Quark checkout."
        "keywords": "Hyperloom, quantization, AMD Quark, hyperloom quantize, fp8, mxfp4, ptq, MI355X, AMD GPU, ROCm, LLM inference"
---
# Quantize a model with AMD Quark before a session

A session optimizes the model it is given; it does not quantize it. To optimize a
quantized model, quantize it first with `hyperloom quantize`, which drives
[AMD Quark](https://quark.docs.amd.com/) from a natural-language request, then
start the session on the model it writes:

```bash
hyperloom quantize --prompt "fp8 global scheme, fp8 kv_cache, exclude lm_head" \
  --workspace /data/quantize/my-model --quark-root /opt/amd/Quark
hyperloom run --model <quantized_model_dir> --precision fp8
```

## The first command: `hyperloom quantize`

`--prompt` (the request) and `--workspace` are required. Each run writes its
manifest, reports and the quantized model under `runs/<run_id>/` in the
workspace. When it ends, the command prints a JSON summary on stdout:

| Key | What it holds |
|---|---|
| `status` | How the run ended: `success`, `partial` (the run's validation or eval is incomplete, or its manifest names no model) or `failed`. |
| `quantized_model_dir` | The quantized model: the `--model` of the session. |
| `run_dir` | The run's directory under the workspace. |
| `assessment` | The run's assessment of the quantized model. |

When `status` is `failed` the command exits 1, so a script that runs both
commands with `set -e` starts no session. The prompt names the scheme, for
example `fp8`, `ptpc_fp8`, `mxfp4` or `mxfp4_fp8`, and what to leave out.
`mxfp4` and `mxfp4_fp8` need a card whose arch has an FP4 rate (gfx950:
MI350X, MI355X).

The other options:

- `--quark-root DIR`: the Quark checkout; default `QUARK_ROOT`.
- `--acceptable-eval-gap FLOAT`: the largest relative quality gap the run accepts
  (`0.03` is 3%); default the gap the prompt states, else 0.03.
- `--max-requantize-attempts N`: how many times the run may quantize again after
  a failed attempt another attempt may fix (the agent stopped, or the model lacks
  its weights or fails the tensor-name check) and whose agent wrote a fix
  hypothesis; default 1.
- `--interactive auto|on|off`: whether Quark's checkpoints are relayed to the
  terminal; `auto` (default) decides by whether it is one.
- `--verbose`: stream the run's output lines to stderr.

## The second command: `hyperloom run`

Give the session `quantized_model_dir` as `--model`, and `--precision` for the
scheme the model was quantized to (for example `fp8` or `fp4`), since the
checkpoint's own `config.json` may name the quantizer rather than the precision.
The rest of the session is any session's; see
[Run a Hyperloom session](run-multibranch.md).

## Quark checkout

`hyperloom quantize` requires an AMD Quark checkout. Hyperloom does not bundle
Quark or implement quantization itself; it invokes Quark's published skills
(`quark-torch-ptq` -> `quark-torch-result-validator` -> `quark-torch-llm-eval`)
end to end.

Quark is open-sourced at
[`https://github.com/amd/Quark.git`](https://github.com/amd/Quark.git) and is
also published on PyPI (`pip install amd-quark`). The
`.claude/skills/quark-torch-*` skill entry points that Hyperloom drives ship on
the `release/0.12` branch (and later), so clone that branch. The checkout given
as `--quark-root` or `QUARK_ROOT` must contain
`.claude/skills/quark-torch-ptq/SKILL.md` plus the validator and eval skills.

## Evaluation without Docker

Quark's `quark-torch-llm-eval` runs its evaluation in a container. On a host
without Docker it runs in the host's Python instead, which must hold the serving
framework and lm-eval, and it installs neither. Install lm-eval there before the
run:

```bash
python3 -m pip install "lm_eval[api]==0.4.13"
```

Without it the run writes `eval_skipped.txt` and ends `partial`, with no score
for the quantized model.
