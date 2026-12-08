# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Unit tests for apply_multi_node_invalid_variants."""

from __future__ import annotations

import pytest

from hyperloom_common.env import EnvValueError
from hyperloom.orchestrator.actions.executors import _multi_node_env as mn
from hyperloom.orchestrator.actions.executors.grid._grid_base import GridVariant
from hyperloom.orchestrator.actions.executors.grid._grid_variant_filter import (
    apply_multi_node_invalid_variants,
)


def _v(name: str, *, args: str = "") -> GridVariant:
    return GridVariant(name=name, extra_server_args=args)


@pytest.fixture()
def _multi_node(monkeypatch):
    monkeypatch.setattr(mn, "is_multi_node", lambda: True)


def test_single_node_is_a_strict_noop(monkeypatch):
    monkeypatch.setattr(mn, "is_multi_node", lambda: False)
    monkeypatch.setenv("CONC", "64")
    grid = [
        _v("low-graph", args="--cuda-graph-max-bs 8"),
        _v("keep", args="--cuda-graph-max-bs 64"),
    ]
    kept, dropped = apply_multi_node_invalid_variants(grid)
    # Identity is the production contract: single-node returns the input list (`return grid, []`), not a copy.
    assert kept is grid
    assert dropped == []


def test_multi_node_drops_cuda_graph_max_bs_below_conc(_multi_node, monkeypatch):
    monkeypatch.setenv("CONC", "64")
    grid = [
        _v("space-form", args="--cuda-graph-max-bs 32"),
        _v("equals-form", args="--cuda_graph_max_bs=8"),
        _v("at-threshold", args="--cuda-graph-max-bs 64"),
        _v("above", args="--cuda-graph-max-bs 128"),
        _v("no-flag", args="--chunked-prefill-size 8192"),
    ]
    kept, dropped = apply_multi_node_invalid_variants(grid)
    assert [v.name for v in kept] == ["at-threshold", "above", "no-flag"]
    assert [row["name"] for row in dropped] == ["space-form", "equals-form"]
    assert all(row["source"] == "multi_node_invalid" for row in dropped)
    assert "CONC=64" in dropped[0]["reason"]
    assert "cuda_graph_max_bs=32" in dropped[0]["reason"]


def test_an_unparseable_conc_stops_the_filter_naming_it(_multi_node, monkeypatch):
    monkeypatch.setenv("CONC", "not-an-int")

    with pytest.raises(EnvValueError, match="CONC='not-an-int'"):
        apply_multi_node_invalid_variants([_v("below-default", args="--cuda-graph-max-bs 32")])


def test_conc_zero_does_not_drop(_multi_node, monkeypatch):
    # Documents observable behaviour: CONC=0 never drops anything.
    monkeypatch.setenv("CONC", "0")
    grid = [_v("low-graph", args="--cuda-graph-max-bs 1")]
    kept, dropped = apply_multi_node_invalid_variants(grid)
    assert [v.name for v in kept] == ["low-graph"]
    assert dropped == []


def test_multi_node_flag_in_non_leading_position_is_detected(_multi_node, monkeypatch):
    """The filter uses re.search(), not re.match() — flag anywhere in the string must fire."""
    monkeypatch.setenv("CONC", "64")
    grid = [
        _v("multi-flag-drop", args="--tp 8 --cuda-graph-max-bs 32"),
        _v("multi-flag-keep", args="--tp 8 --cuda-graph-max-bs 128"),
    ]
    kept, dropped = apply_multi_node_invalid_variants(grid)
    assert [v.name for v in kept] == ["multi-flag-keep"]
    assert [row["name"] for row in dropped] == ["multi-flag-drop"]
    assert "cuda_graph_max_bs=32" in dropped[0]["reason"]
    assert "CONC=64" in dropped[0]["reason"]


@pytest.mark.parametrize("conc", [None, ""], ids=["unset", "empty"])
def test_a_conc_that_yields_no_number_falls_back_to_64(_multi_node, monkeypatch, conc):
    """Absent and empty reach the same default, and the reason says which."""
    if conc is None:
        monkeypatch.delenv("CONC", raising=False)
    else:
        monkeypatch.setenv("CONC", conc)
    grid = [
        _v("below-default", args="--cuda-graph-max-bs 32"),
        _v("at-default", args="--cuda-graph-max-bs 64"),
    ]
    kept, dropped = apply_multi_node_invalid_variants(grid)
    assert [v.name for v in kept] == ["at-default"]
    assert [row["name"] for row in dropped] == ["below-default"]
    assert "CONC=64" in dropped[0]["reason"]
    assert "cuda_graph_max_bs=32" in dropped[0]["reason"]


def test_none_extra_server_args_is_treated_as_empty(_multi_node, monkeypatch):
    """`v.extra_server_args or ""` must not raise or match when args is None."""
    monkeypatch.setenv("CONC", "64")
    v = GridVariant(name="none-args", extra_server_args=None)
    kept, dropped = apply_multi_node_invalid_variants([v])
    assert kept == [v]
    assert dropped == []
