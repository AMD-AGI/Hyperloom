#!/usr/bin/env python3
"""Primus's training entry point (``primus/cli/main.py``) with a probe of the gradients of step 0, the first step, for
the loss mode of ``bench.sh`` (``primus-cli direct --script``). It changes nothing the run computes.

MaxText's train step clips the raw gradients with ``maxtext_utils.apply_gradient_clipping`` (with a positive
``gradient_clipping_threshold``, as every recipe has). The probe wraps that function: inside the jitted step it computes
the norm of each parameter's gradient, which XLA reduces over the mesh, and hands them to the host with
``jax.debug.callback``. Each norm gets a key that does not depend on how the model is laid out:

- a parameter of the scanned decoder layers (a stack whose ``param_scan_axis`` is the layer) is one key per layer,
  ``L<layer number from 1>/<path inside the layer>``, the experts of a layer one key (their stack is one parameter); a
  layer of its own (``decoder/layers_<n>`` with ``scan_layers`` off) gets the same keys;
- any other parameter keeps its path.

The first call writes ``{key: norm}`` to ``$HL_GRAD_NORMS``. A run whose step never calls the wrapped function writes
nothing, and the bench script fails it rather than leave the loss check without its fingerprint.
"""

from __future__ import annotations

import importlib.abc
import importlib.util
import json
import math
import os
import re
import runpy
import sys
import threading
from pathlib import Path

TARGETS = ("maxtext.utils.maxtext_utils", "maxtext.trainers.pre_train.train")
#: A parameter path inside the stack of scanned decoder layers, and one inside a decoder layer of its own (with
#: ``scan_layers`` off).
_SCANNED = re.compile(r"(?:^|/)decoder/(?:\w*layers)(?:/|$)")
_UNSCANNED = re.compile(r"(?:^|/)decoder/\w*layers_(?P<layer>\d+)/")
_STATE = {"config": None, "written": False}
_LOCK = threading.Lock()


def _segment(entry) -> str:
    for attr in ("key", "name", "idx"):
        if hasattr(entry, attr):
            return str(getattr(entry, attr))
    return str(entry)


def _norms(grads):
    """Each gradient's norm, per layer for the scanned decoder stack (traced: runs inside the jitted step)."""
    import jax
    import jax.numpy as jnp

    config = _STATE["config"]
    scan_axis = int(getattr(config, "param_scan_axis", 1)) if config is not None else 1
    scanned = config is None or bool(getattr(config, "scan_layers", True))
    norms = {}
    for path, leaf in jax.tree_util.tree_flatten_with_path(grads)[0]:
        name = "/".join(_segment(entry) for entry in path if _segment(entry) not in ("value", "raw_value"))
        if not hasattr(leaf, "ndim"):
            continue
        squares = jnp.square(leaf.astype(jnp.float32))
        if scanned and _SCANNED.search(name) and leaf.ndim > scan_axis:
            axes = tuple(axis for axis in range(leaf.ndim) if axis != scan_axis)
            norms[name] = jnp.sqrt(jnp.sum(squares, axis=axes))
        else:
            norms[name] = jnp.sqrt(jnp.sum(squares))
    return norms


def _write(norms) -> None:
    import numpy as np

    with _LOCK:  # a callback of a computation over several devices can run once per device, concurrently
        if _STATE["written"]:
            return
        _STATE["written"] = True
    keys = {}
    for name, value in norms.items():
        values = [float(v) for v in np.asarray(value, dtype=np.float64).reshape(-1)]
        unscanned = _UNSCANNED.search(name)
        if unscanned is not None:
            keys[f"L{int(unscanned['layer']) + 1}/{name[unscanned.end() :]}"] = values[0]
            continue
        if len(values) == 1 and not _SCANNED.search(name):
            keys[name] = values[0]
            continue
        inside = _SCANNED.sub("/", name, count=1).strip("/")
        for layer, norm in enumerate(values, start=1):
            keys[f"L{layer}/{inside}"] = norm
    if any(not math.isfinite(norm) for norm in keys.values()):
        print("gradient probe: a gradient norm of step 0 is not finite", file=sys.stderr)
    Path(os.environ["HL_GRAD_NORMS"]).write_text(json.dumps(dict(sorted(keys.items())), indent=1))
    print(f"gradient probe: wrote {len(keys)} gradient norms of step 0 to {os.environ['HL_GRAD_NORMS']}")


def probe_clipping(module) -> None:
    import jax

    original = module.apply_gradient_clipping

    def apply_gradient_clipping(raw_grads, state, clipping_threshold):
        jax.debug.callback(_write, _norms(raw_grads))
        return original(raw_grads, state, clipping_threshold)

    module.apply_gradient_clipping = apply_gradient_clipping


def probe_train_step(module) -> None:
    """Keep the step's config, which says how the decoder layers are stacked."""
    original = module.train_step

    def train_step(model, config, *args, **kwargs):
        _STATE["config"] = config
        return original(model, config, *args, **kwargs)

    module.train_step = train_step


class ProbeOnImport(importlib.abc.MetaPathFinder):
    """Wraps the functions as their modules are first imported, before the trainer binds them."""

    def __init__(self) -> None:
        self.pending = {TARGETS[0]: probe_clipping, TARGETS[1]: probe_train_step}

    def find_spec(self, name, path=None, target=None):
        wrap = self.pending.pop(name, None)
        if wrap is None:
            return None
        if not self.pending:
            sys.meta_path.remove(self)
        spec = importlib.util.find_spec(name)
        loader = spec.loader
        run_module = loader.exec_module

        def exec_module(module):
            run_module(module)
            wrap(module)

        loader.exec_module = exec_module
        return spec


def main() -> None:
    entry = Path(__file__).resolve().parent.parent / "primus" / "cli" / "main.py"
    sys.meta_path.insert(0, ProbeOnImport())
    sys.argv[0] = str(entry)
    sys.path[0] = str(entry.parent)
    runpy.run_path(str(entry), run_name="__main__")


if __name__ == "__main__":
    main()
