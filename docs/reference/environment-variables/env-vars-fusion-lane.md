---
myst:
    html_meta:
        "description": "Fusion lane variable for Hyperloom: the measured calibration points forge-fuse interpolates a fusion recipe's predicted gain from."
        "keywords": "Hyperloom, environment variables, fusion lane, forge-fuse, FORGE_FUSION_CALIBRATION"
---
# Hyperloom Fusion lane

KernelForge's `forge-fuse` workflow (`src/kernelforge/workflows/forge_fusion/`)
reads this variable when it predicts the gain of a fusion recipe.

| Variable                       | Default                       | Description                                                                                                                                                                                       |
|--------------------------------|-------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `FORGE_FUSION_CALIBRATION` | Unset (built-in discount) | Opt-in: path to a JSON list of measured `{"share", "gain"}` points; when set, a recipe's predicted gain is interpolated from them instead of the built-in discount. |
