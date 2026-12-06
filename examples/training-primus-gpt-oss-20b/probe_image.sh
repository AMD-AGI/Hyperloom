#!/bin/bash
# What a training image ships: where its Primus is and at which commit, the Megatron-LM it vendors, the Primus-Turbo
# source its installed primus_turbo was built from, and the versions of torch, Megatron, Primus-Turbo and the other
# kernel libraries. Run inside the image, from this directory:
#   rgpu run -s <session> --src . --image docker.io/rocm/primus:v26.10 --gpus 0 -- bash probe_image.sh
for d in /workspace/Primus /opt/Primus /Primus; do
  if [ -d "$d" ]; then
    echo "PRIMUS_DIR=$d"
    git -C "$d" log -1 --format='%H %ad %s' --date=short 2>/dev/null
    git -C "$d/third_party/Megatron-LM" log -1 --format='Megatron-LM %H' 2>/dev/null
    export PYTHONPATH=$d/third_party/Megatron-LM:${PYTHONPATH:-}
  fi
done
python - <<'PY'
import importlib.metadata

print("primus_turbo built from", importlib.metadata.distribution("primus_turbo").read_text("direct_url.json"))
PY
git -C /workspace/Primus-Turbo log -1 --format='Primus-Turbo source /workspace/Primus-Turbo %H' 2>/dev/null
python - <<'PY'
import importlib

for name in ["torch", "megatron.core", "primus_turbo", "transformer_engine", "aiter"]:
    try:
        module = importlib.import_module(name)
        print(name, getattr(module, "__version__", "?"), getattr(module, "__file__", ""))
    except Exception as error:
        print(name, "IMPORT FAIL", type(error).__name__, error)
PY
