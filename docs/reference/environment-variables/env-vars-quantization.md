---
myst:
    html_meta:
        "description": "Quantization variables for Hyperloom: the AMD Quark checkout the quantization agent behind hyperloom quantize uses, and how strictly it grades a skipped validation."
        "keywords": "Hyperloom, environment variables, quantization, QUARK_ROOT, HYPERLOOM_QUANT_STRICT_VALIDATION, AMD Quark, PTQ, hyperloom quantize"
---
# Hyperloom Quantization

| Variable | Default | Description |
|----------|---------|-------------|
| `QUARK_ROOT` | Unset | AMD Quark checkout used by the quantization agent. `hyperloom quantize --quark-root` overrides it; with neither set, the quantization fails as `quark_root_missing`. |
| `HYPERLOOM_QUANT_STRICT_VALIDATION` | On | Whether a quantization whose required checksum or config validation was skipped (`must_validate_skipped`) ends as `failed` (on) or `partial` (off). Takes `1`/`true`/`yes`/`on` or `0`/`false`/`no`/`off`; any other value raises `EnvValueError`. |
