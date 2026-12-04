# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A session starts from an enablement handover only when it can take it over, names in its recipes what the
enablement left in the environment, and measures only where the environment still is the one handed over."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

from hyperloom.common.outside_facts.component_layout import PACKAGE_BASE
from hyperloom.common.provenance import probe_environment_closure
from hyperloom.contracts.enablement_handover import (
    HANDOVER_FILE,
    HandoverComponent,
    HandoverEnvironment,
    HandoverError,
    InstalledFile,
    Inventory,
    SetupScript,
)
from hyperloom.contracts.recipe import PatchRef
from hyperloom.measure.compile import PackageBase
from hyperloom_multibranch.tests.handovers import IMAGE, enabled_handover, put, stopped_handover
from hyperloom_multibranch.toolbox import enablement_handover
from hyperloom_multibranch.toolbox.enablement_handover import (
    EnvironmentMismatch,
    HandoverRefused,
    accept_handover,
    environment_differences,
    keep_handover,
    kept_handover,
    require_environment,
)

FIRST = (
    b"diff --git a/vllm/config.py b/vllm/config.py\n--- a/vllm/config.py\n+++ b/vllm/config.py\n"
    b"@@ -1 +1 @@\n-seqs = 128\n+seqs = 256\n"
)
SECOND = (
    b"diff --git a/vllm/config.py b/vllm/config.py\n--- a/vllm/config.py\n+++ b/vllm/config.py\n"
    b"@@ -1 +1 @@\n-seqs = 256\n+seqs = 512\n"
)
OTHER_IMAGE = "sha256:" + "2" * 64


def _patched(directory: Path, *, in_place: bool = True, base_commit: str = "") -> HandoverComponent:
    refs = [put(directory, f"patch/vllm/000{index}-fix.patch", data) for index, data in enumerate((FIRST, SECOND), 1)]
    return HandoverComponent(
        "vllm", tuple(PatchRef(ref.path, ref.sha256) for ref in refs), in_place, base_commit=base_commit
    )


def _setup(directory: Path) -> SetupScript:
    return SetupScript(put(directory, "setup.sh", b"#!/bin/sh\npip install demo==1.0\n"), ("a" * 64,))


def _installed(directory: Path, target: Path) -> InstalledFile:
    target.write_bytes(b"table = 1\n")
    return InstalledFile(str(target), put(directory, "files/000_table.py", b"table = 1\n"))


@pytest.fixture
def package(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The installed vLLM package the patches of :func:`_patched` are checked against, holding both of them."""

    installed = tmp_path / "site-packages" / "vllm"
    installed.mkdir(parents=True)
    (installed / "config.py").write_text("seqs = 512\n")
    bases = {PACKAGE_BASE: PackageBase("vllm", installed, "vllm", "0.9.0")}
    monkeypatch.setattr(enablement_handover, "component_bases", lambda _: bases)
    return installed


def test_a_handover_of_flags_and_environment_alone_is_accepted_and_leaves_nothing_unexpressed(tmp_path: Path) -> None:
    session = accept_handover(enabled_handover(tmp_path / "handover"), IMAGE)

    assert session.base_launch == tmp_path / "handover" / "base_launch.json"
    assert session.unexpressed() == ()
    assert session.upstream_commit("vllm") == ""


def test_what_the_enablement_left_in_the_environment_is_unexpressed_entry_by_entry(tmp_path: Path) -> None:
    directory = tmp_path / "handover"
    environment = HandoverEnvironment(
        setup=_setup(directory),
        files=(_installed(directory, tmp_path / "my table.py"),),
        inventory=Inventory("/usr/bin/python3", "3.12.3", {"demo": "1.0"}, changed={"demo": ""}),
    )
    enabled_handover(
        directory,
        components=(_patched(directory, base_commit="ab" * 20),),
        environment=environment,
        unexpressed=("launch_env:HF_TOKEN",),
    )

    session = accept_handover(directory, IMAGE)

    assert session.unexpressed() == (
        "environment_closure",
        f"kept_artifacts:{tmp_path}/my_table.py",
        "launch_env:HF_TOKEN",
        "patch:vllm/0001-fix.patch",
        "patch:vllm/0002-fix.patch",
        "setup_commands",
    )
    assert session.upstream_commit("vllm") == "ab" * 20
    assert session.summary()["session_id"] == "enablement-session-1"


def test_a_handover_no_session_can_start_from_is_refused_each_for_its_own_reason(tmp_path: Path) -> None:
    with pytest.raises(HandoverRefused, match="did not enable .enablement_attempts_exhausted."):
        accept_handover(stopped_handover(tmp_path / "stopped"), IMAGE)
    with pytest.raises(HandoverRefused, match="runtime or a native build .*`hyperloom optimize`"):
        accept_handover(enabled_handover(tmp_path / "runtime", unexpressed=("active_runtime",)), IMAGE)
    apart = tmp_path / "apart"
    with pytest.raises(HandoverRefused, match="patches of vllm that are not applied in the environment"):
        accept_handover(enabled_handover(apart, components=(_patched(apart, in_place=False),)), IMAGE)
    with pytest.raises(HandoverRefused, match=f"written on the image {IMAGE}, and this host declares {OTHER_IMAGE}"):
        accept_handover(enabled_handover(tmp_path / "image"), OTHER_IMAGE)
    with pytest.raises(HandoverRefused, match="is no handover a session can read"):
        accept_handover(tmp_path / "absent", IMAGE)


def test_a_handover_whose_file_changed_after_it_was_written_is_refused(tmp_path: Path) -> None:
    directory = tmp_path / "handover"
    enabled_handover(directory, environment=HandoverEnvironment(setup=_setup(directory)))
    (directory / "setup.sh").write_text("pip install other\n")

    with pytest.raises(HandoverRefused, match="setup.sh has sha256"):
        accept_handover(directory, IMAGE)


def test_a_handover_written_on_no_declared_image_is_accepted_on_any(tmp_path: Path) -> None:
    assert accept_handover(enabled_handover(tmp_path / "handover", image_digest=""), OTHER_IMAGE).unexpressed() == ()


def test_a_session_keeps_its_own_copy_and_reads_it_once_the_source_is_gone(tmp_path: Path) -> None:
    source = tmp_path / "handover"
    enabled_handover(source, components=(_patched(source),), environment=HandoverEnvironment(setup=_setup(source)))
    (source / "notes.txt").write_text("not part of the handover")
    kept = tmp_path / "session" / "MB-handover"
    assert kept_handover(kept) is None

    first = keep_handover(source, kept)
    (source / HANDOVER_FILE).unlink()

    assert keep_handover(source, kept) == first == kept_handover(kept)
    assert first.directory == kept and not (kept / "notes.txt").exists()
    assert sorted(path.name for path in (kept / "patch" / "vllm").iterdir()) == ["0001-fix.patch", "0002-fix.patch"]
    (kept / "setup.sh").write_text("edited")
    with pytest.raises(HandoverError, match="setup.sh has sha256"):
        kept_handover(kept)


def test_the_environment_the_handover_was_written_in_has_no_difference(tmp_path: Path, package: Path) -> None:
    directory = tmp_path / "handover"
    environment = HandoverEnvironment(
        setup=_setup(directory),
        files=(_installed(directory, tmp_path / "table.py"),),
        inventory=_inventory(changed={"pip": "0"}),
    )
    session = accept_handover(
        enabled_handover(directory, components=(_patched(directory),), environment=environment), IMAGE
    )

    assert environment_differences(session, sys.executable) == []
    require_environment(session, sys.executable)


def _inventory(**fields: object) -> Inventory:
    """The inventory of this interpreter, in which the setup changed ``changed``."""

    closure, _ = probe_environment_closure(sys.executable, env={})
    return Inventory(sys.executable, closure["interpreter_tag"], closure["distributions"], **fields)


def test_an_installed_file_that_changed_and_a_patch_that_is_gone_are_differences(tmp_path: Path, package: Path) -> None:
    directory = tmp_path / "handover"
    environment = HandoverEnvironment(setup=_setup(directory), files=(_installed(directory, tmp_path / "table.py"),))
    session = accept_handover(
        enabled_handover(directory, components=(_patched(directory),), environment=environment), IMAGE
    )
    (tmp_path / "table.py").write_text("table = 0\n")
    (package / "config.py").write_text("seqs = 256\n")

    differences = environment_differences(session, sys.executable)

    assert len(differences) == 2
    assert differences[0].startswith(f"{tmp_path}/table.py is not the file the enablement installed there")
    assert differences[1] == "patch/vllm/0002-fix.patch is not applied to the installed vllm"
    with pytest.raises(EnvironmentMismatch) as refused:
        require_environment(session, sys.executable)
    assert f"run {directory}/setup.sh" in str(refused.value)
    assert f"apply the patches under {directory}/patch" in str(refused.value)


def test_a_missing_installed_file_and_an_uninstalled_component_are_differences(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = tmp_path / "handover"
    environment = HandoverEnvironment(files=(_installed(directory, tmp_path / "table.py"),))
    session = accept_handover(
        enabled_handover(directory, components=(_patched(directory),), environment=environment), IMAGE
    )
    (tmp_path / "table.py").unlink()
    monkeypatch.setitem(sys.modules, "vllm", None)

    differences = environment_differences(session, sys.executable)

    assert "sha256 missing" in differences[0]
    assert differences[1].startswith("the source of vllm cannot be found: package vllm is not installed")


def test_another_interpreter_or_another_version_of_a_changed_distribution_is_a_difference(tmp_path: Path) -> None:
    inventory = _inventory(changed={"pip": "0", "no-such-distribution": "", "gone": "1.0"})
    drifted = Inventory(
        inventory.interpreter,
        "2.7.18",
        {**inventory.distributions, "pip": "0.0.1", "no-such-distribution": "3.0"},
        inventory.changed,
    )
    session = accept_handover(
        enabled_handover(tmp_path / "handover", environment=HandoverEnvironment(inventory=drifted)), IMAGE
    )

    differences = environment_differences(session, sys.executable)

    assert differences[0].startswith(f"the server runs Python {inventory.interpreter_tag}")
    assert differences[1] == "no-such-distribution is not installed, the handover was measured with 3.0"
    assert differences[2].startswith("pip is ") and differences[2].endswith("the handover was measured with 0.0.1")
    assert len(differences) == 3
    assert environment_differences(session, str(tmp_path / "no-python")) == [
        f"the interpreter {tmp_path}/no-python the server runs with cannot be read"
    ]


def test_the_summary_names_the_handover_by_the_hash_of_its_document(tmp_path: Path) -> None:
    directory = enabled_handover(tmp_path / "handover")
    document = (directory / HANDOVER_FILE).read_bytes()

    assert accept_handover(directory, IMAGE).summary() == {
        "session_id": json.loads(document)["identity"]["session_id"],
        "sha256": hashlib.sha256(document).hexdigest(),
        "directory": str(directory),
        "unexpressed": [],
    }
