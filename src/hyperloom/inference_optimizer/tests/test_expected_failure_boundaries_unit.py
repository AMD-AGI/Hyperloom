# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Handlers that continue on an expected failure catch exactly that failure and let anything else propagate."""

from __future__ import annotations

import importlib.abc
import importlib.metadata
import sys
import types

import httpx
import pytest

from hyperloom.inference_optimizer.cli import model_catalog
from hyperloom.inference_optimizer.recipe_snapshot_constants import (
    DEFAULT_FRAMEWORK_VERSION_SLUG,
    detect_framework_version,
)
from hyperloom.inference_optimizer.tools import backfill_langfuse


class _ExplodingFinder(importlib.abc.MetaPathFinder):
    def __init__(self, name: str, error: type[Exception]) -> None:
        self._name = name
        self._error = error

    def find_spec(self, fullname, path=None, target=None):
        if fullname == self._name:
            raise self._error(f"{fullname} is broken")


@pytest.fixture
def break_import(monkeypatch):
    """Return a function that makes ``import <name>`` raise ``error`` (RuntimeError by default)."""

    def _break(name: str, error: type[Exception] = RuntimeError) -> None:
        parts = name.split(".")
        for depth in range(1, len(parts)):
            parent = types.ModuleType(".".join(parts[:depth]))
            parent.__path__ = []
            monkeypatch.setitem(sys.modules, parent.__name__, parent)
        monkeypatch.delitem(sys.modules, name, raising=False)
        monkeypatch.setattr(sys, "meta_path", [_ExplodingFinder(name, error), *sys.meta_path])

    return _break


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for name in ("HYPERLOOM_RESOLVED_FRAMEWORK", "HYPERLOOM_RESOLVED_FRAMEWORK_PYTHON"):
        monkeypatch.delenv(name, raising=False)


_IMPORT_SITES = {
    "framework_version": ("vllm", lambda: detect_framework_version("vllm")),
    "backfill_ingest": ("langfuse", lambda: backfill_langfuse.ingest({})),
}


@pytest.mark.parametrize(("module", "call"), _IMPORT_SITES.values(), ids=_IMPORT_SITES)
def test_unexpected_import_error_propagates(break_import, module, call):
    break_import(module)

    with pytest.raises(RuntimeError, match=f"{module} is broken"):
        call()


_EXPECTED_IMPORT_FAILURES = [
    ("vllm", ImportError, lambda: detect_framework_version("vllm"), DEFAULT_FRAMEWORK_VERSION_SLUG),
    ("vllm", OSError, lambda: detect_framework_version("vllm"), DEFAULT_FRAMEWORK_VERSION_SLUG),
    ("langfuse", ImportError, lambda: backfill_langfuse.ingest({}), 3),
]


@pytest.mark.parametrize(("module", "error", "call", "expected"), _EXPECTED_IMPORT_FAILURES)
def test_an_expected_import_failure_falls_back(monkeypatch, break_import, module, error, call, expected):
    break_import(module, error)
    monkeypatch.setattr(importlib.metadata, "version", _raising_not_installed)

    assert call() == expected


def _raising_not_installed(name):
    raise importlib.metadata.PackageNotFoundError(name)


@pytest.fixture
def catalog_probe(monkeypatch):
    monkeypatch.setattr(model_catalog, "_CATALOG_RETRY_DELAYS_SEC", ())

    def _probe(failure):
        def fake_get(*_args, **_kwargs):
            raise failure

        monkeypatch.setattr(httpx, "get", fake_get)
        return model_catalog._probe_llm_catalog(base_url="http://gateway", api_key="k")

    return _probe


@pytest.mark.parametrize(
    "failure",
    [httpx.ConnectError("refused"), httpx.ReadTimeout("slow"), httpx.InvalidURL("bad url")],
)
def test_catalog_probe_gives_up_on_a_transport_failure(catalog_probe, failure):
    assert catalog_probe(failure) is None


def test_catalog_probe_lets_an_unexpected_error_propagate(catalog_probe):
    with pytest.raises(RuntimeError, match="client bug"):
        catalog_probe(RuntimeError("client bug"))
