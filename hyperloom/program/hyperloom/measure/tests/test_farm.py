# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The farm against a real installed package (PyYAML) and the interpreter running the tests."""

from __future__ import annotations

import hashlib
import importlib.metadata
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from hyperloom.common.benchmark_config import BenchmarkPointError
from hyperloom.measure.farm import (
    BuiltRoot,
    FarmError,
    FrameworkVersionMismatch,
    build_farm,
    check_framework_versions,
    installed_version,
    launch_environment,
    locate_package,
    place_farm,
    prepend_pythonpath,
    server_environment,
    server_python,
    verify_farm,
)
from hyperloom.measure.jit.native.laying import NativeLayError
from hyperloom.measure.spec import EnvEntry, EnvRoot

INSTALLED = Path(yaml.__file__).parent
MARKER = b"MARKER = 'rebuilt'\nfrom yaml import *  # noqa\n"
#: The installed PyYAML's version: what a compile on this interpreter records for a root over it.
VERSION = importlib.metadata.version("PyYAML")


def _address(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def _root(*entries: EnvEntry, kind: str = "package", version: str = VERSION, dist: str = "PyYAML") -> EnvRoot:
    return EnvRoot("yaml", kind, "yaml", dist, version, tuple(entries))


def _blobs(*datas: bytes):
    store = {_address(d): d for d in datas}

    def read(address: str) -> bytes:
        return store[address]

    return read


def _build(tmp_path, *entries, read=None):
    return build_farm([_root(*entries)], tmp_path / "farm", python=sys.executable, read_blob=read or _blobs())


def test_untouched_files_are_links_to_the_image_and_the_image_is_not_written(tmp_path):
    before = sorted(p.name for p in INSTALLED.iterdir())

    farm = _build(tmp_path, EnvEntry("error.py", "delete"))

    assert (farm.site / "yaml" / "loader.py").is_symlink()
    assert (farm.site / "yaml" / "loader.py").resolve() == (INSTALLED / "loader.py").resolve()
    assert sorted(p.name for p in INSTALLED.iterdir()) == before


def test_an_upsert_is_a_real_copy_with_its_mode_and_a_delete_is_absent(tmp_path):
    entries = (
        EnvEntry("error.py", "delete"),
        EnvEntry("new_dir/added.py", "upsert", _address(b"x = 1\n"), "0640"),
    )

    farm = _build(tmp_path, *entries, read=_blobs(b"x = 1\n"))

    added = farm.site / "yaml" / "new_dir" / "added.py"
    assert added.read_bytes() == b"x = 1\n" and not added.is_symlink() and oct(added.stat().st_mode & 0o777) == "0o640"
    assert not (farm.site / "yaml" / "error.py").exists()


def test_a_replaced_file_is_the_rebuilt_one_not_the_images(tmp_path):
    entry = EnvEntry("__init__.py", "upsert", _address(MARKER), "0644")

    farm = _build(tmp_path, entry, read=_blobs(MARKER))

    assert (farm.site / "yaml" / "__init__.py").read_bytes() == MARKER
    assert (INSTALLED / "__init__.py").read_bytes() != MARKER


def test_a_blob_that_does_not_hash_to_its_address_is_refused(tmp_path):
    entry = EnvEntry("__init__.py", "upsert", _address(b"good"), "0644")

    with pytest.raises(FarmError, match="does not hash"):
        _build(tmp_path, entry, read=lambda address: b"bad")


def test_deleting_a_file_the_image_does_not_have_is_refused(tmp_path):
    with pytest.raises(FarmError, match="has no such file"):
        _build(tmp_path, EnvEntry("no_such.py", "delete"))


@pytest.mark.parametrize(
    "root",
    [
        _root(EnvEntry("error.py", "delete"), version="0.0.1"),
        # A native-only patch compiles to a runtime root with no entries; its build's outputs are still laid.
        _root(kind="runtime", version="0.0.1"),
    ],
    ids=["files_changed", "a_runtime_root_with_no_entries"],
)
def test_a_root_compiled_against_another_version_is_refused_naming_both_and_nothing_is_laid(root, tmp_path):
    with pytest.raises(FrameworkVersionMismatch, match=f"against PyYAML 0.0.1, .* has PyYAML {VERSION}"):
        build_farm([root], tmp_path / "farm", python=sys.executable, read_blob=_blobs())

    assert not (tmp_path / "farm").exists()


@pytest.mark.parametrize(
    "root",
    [
        _root(EnvEntry("error.py", "delete")),
        _root(version="0.0.1"),
        _root(EnvEntry("error.py", "delete"), version=""),
        _root(EnvEntry("error.py", "delete"), dist="no-such-distribution-hl", version="0.0.1"),
    ],
    ids=["same_version", "changes_nothing", "no_recorded_version", "no_installed_metadata"],
)
def test_a_root_is_compared_only_when_it_changes_files_and_both_versions_are_known(root, tmp_path):
    check_framework_versions([root], python=sys.executable, cwd=tmp_path)


def test_a_runtime_root_is_refused_not_ignored(tmp_path):
    with pytest.raises(FarmError, match="runtime root"):
        build_farm([_root(kind="runtime")], tmp_path / "farm", python=sys.executable, read_blob=_blobs())


def test_an_interpreter_that_cannot_be_started_is_refused_saying_what_it_was_asked(tmp_path):
    missing = str(tmp_path / "no-python")

    with pytest.raises(FarmError, match=f"^cannot ask {re.escape(missing)} where yaml is: "):
        locate_package("yaml", missing, tmp_path)
    with pytest.raises(FarmError, match=f"^cannot ask {re.escape(missing)} which PyYAML it has: "):
        installed_version("PyYAML", missing, tmp_path)


def test_an_interpreter_that_fails_is_refused_with_the_end_of_what_it_said(tmp_path):
    failing = tmp_path / "python"
    failing.write_text("#!/bin/sh\necho the interpreter is broken >&2\nexit 3\n")
    failing.chmod(0o755)

    with pytest.raises(FarmError) as unlocated:
        locate_package("yaml", str(failing), tmp_path)
    with pytest.raises(FarmError) as unversioned:
        installed_version("PyYAML", str(failing), tmp_path)

    assert str(unlocated.value) == f"{failing} cannot import yaml: the interpreter is broken"
    assert str(unversioned.value) == f"{failing} cannot say which PyYAML it has: the interpreter is broken"
    with pytest.raises(FarmError, match=f"^{re.escape(sys.executable)} cannot import no_such_package_hl: $"):
        locate_package("no_such_package_hl", sys.executable, tmp_path)


class _LostBuild:
    """A build store whose record of a build is there and whose outputs are not."""

    def fetch(self, record: object, target: Path) -> None:
        raise NativeLayError("the build's outputs are gone from the store")


@pytest.mark.parametrize("kind", ["runtime", "executable"])
def test_a_build_whose_outputs_cannot_be_copied_out_of_the_store_is_refused_in_the_stores_words(tmp_path, kind):
    built = BuiltRoot(_root(kind=kind), SimpleNamespace(outputs=()), _LostBuild())  # type: ignore[arg-type]

    with pytest.raises(FarmError, match="^the build's outputs are gone from the store$") as refused:
        build_farm([built], tmp_path / "farm", python=sys.executable, read_blob=_blobs())

    assert refused.value.__cause__ is None


def test_a_sheet_that_changes_no_framework_builds_no_farm(tmp_path):
    assert build_farm([], tmp_path / "farm", python=sys.executable, read_blob=_blobs()) is None


def test_prepend_pythonpath_puts_the_farm_first_and_keeps_the_rest_once(tmp_path):
    envs = {"PYTHONPATH": "/rt:/other:/rt"}

    prepend_pythonpath(envs, tmp_path / "site")

    assert envs["PYTHONPATH"] == f"{tmp_path}/site:/rt:/other"


def test_the_python_that_gets_the_yaml_path_imports_the_rebuilt_package(tmp_path):
    entry = EnvEntry("__init__.py", "upsert", _address(MARKER), "0644")
    farm = _build(tmp_path, entry, read=_blobs(MARKER))
    envs: dict = {}
    prepend_pythonpath(envs, farm.site)

    verify_farm(farm, envs, python=sys.executable, cwd=tmp_path)

    done = subprocess.run(
        [sys.executable, "-c", "import yaml; print(yaml.MARKER)"],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        env={"PYTHONPATH": envs["PYTHONPATH"], "PATH": ""},
    )
    assert done.stdout.strip() == "rebuilt"


def test_a_farm_that_is_not_first_on_the_path_is_refused(tmp_path):
    farm = _build(tmp_path, EnvEntry("error.py", "delete"))

    with pytest.raises(FarmError, match="would be imported from"):
        verify_farm(farm, {"PYTHONPATH": ""}, python=sys.executable, cwd=tmp_path)


def test_a_farm_that_rebuilds_no_aiter_carries_no_meta_directory_and_adds_no_variable(tmp_path):
    farm = _build(tmp_path, EnvEntry("error.py", "delete"))
    point = tmp_path / "point.yaml"
    point.write_text(yaml.safe_dump({"benchmark": {"envs": {"TP": 1}}}), encoding="utf-8")

    envs = place_farm(point, farm, {})

    assert farm.aiter_meta is None
    assert dict(envs) == {"TP": 1, "PYTHONPATH": str(farm.site)}
    assert yaml.safe_load(point.read_text())["benchmark"]["envs"] == dict(envs)


_AGENTX_POINT = {
    "benchmark": {
        "envs": {"A": "benchmark"},
        "agentx": {"enabled": True, "launch_overrides": {"env": {"A": "launch"}, "executable": "/venv/python"}},
    }
}


def test_an_agentx_server_reads_its_launch_not_the_benchmark_envs() -> None:
    assert dict(server_environment(_AGENTX_POINT)) == {"A": "launch"}
    assert server_python(_AGENTX_POINT) == "/venv/python"
    assert dict(server_environment({"benchmark": {"envs": {"A": "benchmark"}}})) == {"A": "benchmark"}


def test_the_server_environment_is_read_only_and_launch_environment_writes_the_point() -> None:
    config = {"benchmark": {"envs": {"A": "1"}}}

    with pytest.raises(TypeError):
        server_environment(config)["B"] = "2"  # type: ignore[index]
    launch_environment(config)["B"] = "2"

    assert config["benchmark"]["envs"] == {"A": "1", "B": "2"}


def test_launch_environment_writes_the_launch_of_an_agentx_point_that_has_none_yet() -> None:
    config = {"benchmark": {"envs": {"A": "benchmark"}, "agentx": {"enabled": True}}}

    launch_environment(config)["B"] = "2"

    assert dict(server_environment(config)) == {"B": "2"}
    assert config["benchmark"]["envs"] == {"A": "benchmark"}


def test_a_point_without_a_benchmark_block_is_refused() -> None:
    with pytest.raises(BenchmarkPointError):
        server_environment({})
