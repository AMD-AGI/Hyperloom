# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The prior-art report: what upstream changed in a recipe's files since the checkout's base, read from a checkout
whose upstream is a local repository."""

from __future__ import annotations

import subprocess
from pathlib import Path

from hyperloom_multibranch.training.prior import prior_art, recipe_files, render

RECIPE = "examples/megatron/configs/MI355X/inkling_large-FP8-pretrain.yaml"


def _git(repo: Path, *args: str) -> str:
    command = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *args]
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip()


def _write(repo: Path, path: str, text: str) -> None:
    (repo / path).parent.mkdir(parents=True, exist_ok=True)
    (repo / path).write_text(text)


def _upstream_and_checkout(tmp_path: Path) -> tuple[Path, Path]:
    upstream = tmp_path / "upstream"
    upstream.mkdir()
    _git(upstream, "init", "-q", "-b", "main")
    _write(upstream, RECIPE, "modules:\n  pre_trainer:\n    model: ${PRIMUS_MODEL:inkling_large}.yaml\n")
    _write(upstream, "primus/configs/models/megatron/inkling_large.yaml", "extends:\n  - inkling_base.yaml\n")
    _write(upstream, "primus/configs/models/megatron/inkling_base.yaml", "num_layers: 66\n")
    _write(upstream, "README.md", "x\n")
    _git(upstream, "add", "-A")
    _git(upstream, "commit", "-q", "-m", "base")
    checkout = tmp_path / "checkout"
    subprocess.run(["git", "clone", "-q", str(upstream), str(checkout)], check=True)
    return upstream, checkout


def test_a_recipe_s_files_are_its_model_and_what_each_extends(tmp_path):
    _, checkout = _upstream_and_checkout(tmp_path)
    assert recipe_files(checkout, RECIPE) == [
        RECIPE,
        "primus/configs/models/megatron/inkling_large.yaml",
        "primus/configs/models/megatron/inkling_base.yaml",
    ]


def test_upstream_s_changes_to_the_recipe_s_files_make_the_checkout_stale(tmp_path):
    upstream, checkout = _upstream_and_checkout(tmp_path)
    prior = prior_art(checkout, RECIPE, "docker.io/rocm/primus:v26.10")
    assert prior.behind == 0 and not prior.stale
    _write(upstream, "README.md", "y\n")
    _git(upstream, "commit", "-qam", "docs only")
    _write(upstream, "primus/configs/models/megatron/inkling_base.yaml", "num_layers: 67\n")
    _git(upstream, "commit", "-qam", "tune inkling")
    prior = prior_art(checkout, RECIPE, "docker.io/rocm/primus:v26.10")
    assert prior.behind == 2 and prior.stale
    assert [commit.split(" ", 1)[1] for commit in prior.recipe_commits] == ["tune inkling"]
    assert "Upstream changed the recipe's files since the base (1 commits):" in render(prior)


def test_a_checkout_without_an_upstream_is_reported_not_raised(tmp_path):
    prior = prior_art(tmp_path, RECIPE, "img:1")
    assert prior.base == "" and prior.notes[0].startswith("upstream not read") and not prior.stale
    assert render(prior)[0] == "Prior art: upstream was not read."
