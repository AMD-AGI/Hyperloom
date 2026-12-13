# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A stand-in for pyplot, for the tests of the sweep's curve: no test draws with what is installed."""

from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType
from typing import Any


def fake_matplotlib(monkeypatch) -> dict[str, Any]:
    """Stands in for pyplot, and returns what the chart asked it to do."""
    calls: dict[str, Any] = {"plots": [], "annotations": [], "labels": [], "titles": [], "closed": False}

    class _Patch:
        def set_facecolor(self, value):
            calls["fig_facecolor"] = value

    class _Fig:
        patch = _Patch()

        def tight_layout(self):
            calls["tight_layout"] = True

        def savefig(self, path, **kwargs):
            calls["saved"] = (path, kwargs)
            Path(path).write_bytes(b"fake-png")

    class _Spine:
        def set_color(self, value):
            calls.setdefault("spines", []).append(value)

    class _LegendText:
        def set_color(self, value):
            calls.setdefault("legend_text_colors", []).append(value)

    class _Legend:
        def get_texts(self):
            return [_LegendText(), _LegendText()]

    class _Ax:
        spines = {"left": _Spine(), "right": _Spine()}

        def set_facecolor(self, value):
            calls["ax_facecolor"] = value

        def plot(self, *args, **kwargs):
            calls["plots"].append((args, kwargs))

        def annotate(self, *args, **kwargs):
            calls["annotations"].append((args, kwargs))

        def set_xlabel(self, value, **kwargs):
            calls["labels"].append(("x", value))

        def set_ylabel(self, value, **kwargs):
            calls["labels"].append(("y", value))

        def set_title(self, value, **kwargs):
            calls["titles"].append(value)

        def grid(self, *args, **kwargs):
            calls["grid"] = (args, kwargs)

        def tick_params(self, **kwargs):
            calls["ticks"] = kwargs

        def legend(self, **kwargs):
            calls["legend"] = kwargs
            return _Legend()

    matplotlib = ModuleType("matplotlib")
    matplotlib.use = lambda backend: calls.setdefault("backend", backend)
    pyplot = ModuleType("matplotlib.pyplot")
    pyplot.subplots = lambda figsize: (_Fig(), _Ax())
    pyplot.close = lambda fig: calls.update({"closed": fig is not None})
    matplotlib.pyplot = pyplot
    monkeypatch.setitem(sys.modules, "matplotlib", matplotlib)
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", pyplot)
    return calls
