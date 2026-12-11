---
myst:
    html_meta:
        "description": "Quantization variables for Hyperloom: the AMD Quark checkout the quantization agent behind hyperloom quantize uses."
        "keywords": "Hyperloom, environment variables, quantization, QUARK_ROOT, AMD Quark, PTQ, hyperloom quantize"
---
# Hyperloom Quantization

| Variable | Default | Description |
|----------|---------|-------------|
| `QUARK_ROOT` | Unset | AMD Quark checkout used by the quantization agent. `hyperloom quantize --quark-root` overrides it; with neither set, the quantization fails as `quark_root_missing`. |
