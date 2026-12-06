#!/bin/bash
# What a JAX training image ships: the commits of its Primus, of the MaxText it installs (editable, at MAXTEXT_PATH)
# and of the Primus-Turbo it installs (editable, built for JAX), and the versions of JAX, Transformer Engine and the
# kernel libraries. Run inside the image, from this directory:
#   rgpu run -s <session> --src . --image docker.io/rocm/jax-training:maxtext-v26.10 --gpus 0 -- bash probe_image.sh
for d in /workspace/Primus "${MAXTEXT_PATH:-/workspace/maxtext}" /workspace/Primus-Turbo; do
  [ -d "$d" ] && echo "$d $(git -C "$d" log -1 --format='%H %ad %s' --date=short 2>/dev/null)"
done
git -C /workspace/Primus submodule status third_party/maxtext 2>/dev/null
python3 - <<'PY'
import importlib

for name in ["jax", "jaxlib", "flax", "transformer_engine", "primus_turbo", "flydsl", "maxtext", "xprof"]:
    try:
        module = importlib.import_module(name)
        print(name, getattr(module, "__version__", "?"), getattr(module, "__file__", ""))
    except Exception as error:
        print(name, "IMPORT FAIL", type(error).__name__, error)
PY
