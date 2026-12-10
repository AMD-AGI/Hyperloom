# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The recipe sources as ``inference_suite``'s fixtures recorded them, for a test that resolves a base offline."""

from __future__ import annotations

import dataclasses
import gzip
import json
from functools import cache
from pathlib import Path

import inference_suite
from hyperloom.launch import resolve
from inference_suite import SourceSnapshot
from inference_suite.recipe.model import InferencexSnapshot, RepoBundle
from inference_suite.recipe.vllm_recipes import VllmRecipesSnapshot

_FIXTURES = Path(inference_suite.__file__).parent / "tests" / "fixtures"


def _load(*parts: str) -> dict:
    return json.loads(gzip.decompress(_FIXTURES.joinpath(*parts).read_bytes()))


@cache
def snapshot() -> SourceSnapshot:
    return SourceSnapshot(
        InferencexSnapshot.from_document(_load("inferencex", "ce35bc935.json.gz")["snapshot"]),
        1_793_000_000,
        sglang_cookbook=RepoBundle.from_document(_load("sglang", "c843608d39.json.gz")),
        vllm_recipes=VllmRecipesSnapshot.from_document(_load("vllm_recipes", "20261106.json.gz")),
        atom_catalog=RepoBundle.from_document(_load("atom", "b90ae9990.json.gz")),
        latest_releases={"sglang": "v0.5.23", "vllm": "v0.32.1", "atom": "v0.1.3"},
    )


def record_fetches(monkeypatch) -> list:
    """Serve :func:`snapshot` to every resolve of the test; returns the ``(query, user_file)`` each one asked with."""
    calls: list = []

    def fetch(query, *, user_file=None, inferencex_commit=""):
        calls.append((query, user_file))
        return dataclasses.replace(snapshot(), user_file=user_file)

    monkeypatch.setattr(resolve, "fetch_sources", fetch)
    return calls
