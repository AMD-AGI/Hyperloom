# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A session publishes the inference_suite staging of the inference_suite this interpreter imports, and fails without
it."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import inference_suite
from hyperloom.measure.runner import suite_publish
from hyperloom.measure.runner.suite_publish import (
    SuitePublishError,
    publish_own_inference_suite,
)

_FAKE_MAIN = """
import json, os, sys
if os.environ.get("FAIL"):
    sys.exit("staging_missing: the interpreter build is pinned at abc")
stagings = sys.argv[sys.argv.index("--stagings") + 1]
print(os.path.join(stagings, "k"))
with open(os.path.join(os.path.dirname(stagings), "seen.json"), "w") as seen:
    json.dump({"argv": sys.argv[1:], "module": __file__}, seen)
"""


def _own_source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The packages this interpreter imports ``inference_suite`` from, whose ``inference_suite`` records how it was
    run."""
    packages = tmp_path / "site-packages"
    package = packages / "inference_suite"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "__main__.py").write_text(_FAKE_MAIN)
    monkeypatch.setattr(inference_suite, "__file__", str(package / "__init__.py"))
    return packages


def test_the_inference_suite_this_interpreter_imports_publishes_for_runners_started_from_this_installation(
    tmp_path, monkeypatch
):
    packages = _own_source(tmp_path, monkeypatch)
    cache = tmp_path / "cache"
    cache.mkdir()

    assert publish_own_inference_suite(cache) == cache / "inference-suite" / "k"
    seen = json.loads((cache / "seen.json").read_text())
    assert seen["argv"] == ["publish", "--stagings", str(cache / "inference-suite")]
    assert Path(seen["module"]).is_relative_to(packages)


def _source_in_two_directories(tmp_path: Path) -> tuple[Path, Path, Path]:
    """An entry's source tree that keeps the suite in one directory and a package the suite imports in another, and
    the two directories; the suite records where it found both."""
    source = tmp_path / "entry" / "source"
    tools, libs = source / "hyperloom" / "tools", source / "hyperloom" / "libs"
    for package in (tools / "inference_suite", libs / "hyperloom_common"):
        package.mkdir(parents=True)
        (package / "__init__.py").write_text("")
    recorded = _FAKE_MAIN.replace('"module": __file__', '"module": __file__, "common": hyperloom_common.__file__')
    (tools / "inference_suite" / "__main__.py").write_text("import hyperloom_common\n" + recorded)
    return source, tools, libs


def test_the_inference_suite_this_interpreter_imports_is_published_with_what_it_imports_from_elsewhere(
    tmp_path, monkeypatch
):
    _, tools, libs = _source_in_two_directories(tmp_path)
    asked = []
    monkeypatch.setattr(suite_publish, "import_roots", lambda package: asked.append(package) or (tools, libs))
    cache = tmp_path / "cache"
    cache.mkdir()

    assert publish_own_inference_suite(cache) == cache / "inference-suite" / "k"

    seen = json.loads((cache / "seen.json").read_text())
    assert Path(seen["module"]).is_relative_to(tools) and Path(seen["common"]).is_relative_to(libs)
    assert asked == [Path(inference_suite.__file__).resolve().parent]


def test_a_failed_publish_is_an_error_naming_its_staging_missing_line(tmp_path, monkeypatch):
    _own_source(tmp_path, monkeypatch)
    monkeypatch.setenv("FAIL", "1")

    with pytest.raises(SuitePublishError, match="exited 1: staging_missing: the interpreter build is pinned at abc"):
        publish_own_inference_suite(tmp_path)
