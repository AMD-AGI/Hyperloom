# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What a handover holds to rebuild its environment, and the check the rebuild ends with."""

from __future__ import annotations

import importlib.metadata
import json
import os
import subprocess
from pathlib import Path

import pytest

from hyperloom.measure.stack_identity import StackIdentity, StackProbeError
from hyperloom_multibranch.enablement import environment, rebuild
from hyperloom_multibranch.enablement.deliverable import RUNTIME, InstallRequest
from hyperloom_multibranch.enablement.driver import Left
from hyperloom_multibranch.enablement.environment import ENVIRONMENT_FILE, ENVIRONMENT_SCHEMA, EnvironmentRecord
from hyperloom_multibranch.enablement.installs import Installed, Tried
from hyperloom_multibranch.enablement.rebuild import FILES_DIR, INSTALLS_DIR, REBUILD_FILE, write_rebuild
from hyperloom_multibranch.enablement.tests.rig import SGLANG_WHEEL

SECRET = "pip install --index-url https://user:hunter2@pypi.internal.test/simple demo==1.0"
FACTS = {"python": "3.12.3", "sglang.version": "0.5.9"}


def _install(tmp_path: Path) -> Installed:
    """An install of an SGLang ref with one package, which also moved a dependency."""
    wheel = tmp_path / "trial" / "wheels" / SGLANG_WHEEL
    wheel.parent.mkdir(parents=True)
    wheel.write_bytes(b"wheel")
    request = InstallRequest(RUNTIME, {"ref": "v0.5.9", "packages": ["transformers==4.57.1"]})
    tried = Tried(request, tmp_path / "trial", (wheel,), ("transformers==4.57.1",), "https://idx.test/simple")
    return Installed(tried, {"sglang": "0.5.9", "tokenizers": "0.22.0", "transformers": "4.57.1"})


@pytest.fixture(autouse=True)
def versions_now(monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    """The versions this interpreter holds as the handover is written; a distribution not named holds none."""
    now: dict[str, str] = {}
    monkeypatch.setattr(rebuild, "installed_version", now.get)
    return now


def _written(tmp_path: Path, left: Left) -> Path:
    directory = tmp_path / "handover"
    directory.mkdir()
    write_rebuild(directory, left, "sglang", FACTS)
    return directory


def test_the_script_makes_each_change_again_in_order_and_ends_with_the_check(tmp_path: Path) -> None:
    kept, gone = tmp_path / "tree" / "template.json", tmp_path / "tree" / "removed.py"
    kept.parent.mkdir()
    kept.write_text("delivered", encoding="utf-8")
    left = Left(("apt-get install -y libfoo", _install(tmp_path), "pip install late==1"), (kept, gone))

    directory = _written(tmp_path, left)

    lines = (directory / REBUILD_FILE).read_text(encoding="utf-8").splitlines()
    body = lines[lines.index("apt-get install -y libfoo") :]
    pip = '"$PYTHON" -m pip install'
    assert body == [
        "apt-get install -y libfoo",
        f'{pip} --no-index --no-deps --force-reinstall --find-links "$HERE/{INSTALLS_DIR}/01" sglang==0.5.9',
        f"{pip} --no-deps --extra-index-url https://idx.test/simple tokenizers==0.22.0 transformers==4.57.1",
        "pip install late==1",
        f'install -D -m 644 "$HERE/{FILES_DIR}/0001-template.json" {kept}',
        f"rm -f {gone}",
        f'exec "$PYTHON" -m hyperloom_multibranch.enablement.environment "$HERE/{ENVIRONMENT_FILE}"',
    ]
    assert (directory / INSTALLS_DIR / "01" / SGLANG_WHEEL).read_bytes() == b"wheel"
    record = json.loads((directory / ENVIRONMENT_FILE).read_text(encoding="utf-8"))
    assert record["schema"] == ENVIRONMENT_SCHEMA and record["stack"] == FACTS
    assert record["distributions"] == {"sglang": "0.5.9", "tokenizers": "0.22.0", "transformers": "4.57.1"}
    assert record["installs"] == [
        {"kind": RUNTIME, "ref": "v0.5.9", "packages": ["transformers==4.57.1"], "resolved": {}}
    ]


def test_a_requirement_that_named_its_own_url_is_installed_again_as_it_was_written(tmp_path: Path) -> None:
    url = "transformers @ git+https://github.com/huggingface/transformers@v4.58.0"
    tried = Tried(InstallRequest(RUNTIME, {"packages": [url]}), tmp_path / "trial", requirements=(url, "demo==1.0"))
    made = Installed(tried, {"demo": "1.0", "transformers": "4.58.0.dev0"})

    script = (_written(tmp_path, Left((made,))) / REBUILD_FILE).read_text(encoding="utf-8")

    assert f"--no-deps demo==1.0 '{url}'" in script and "transformers==" not in script


def test_the_record_holds_the_versions_as_the_handover_is_written(tmp_path: Path, versions_now: dict[str, str]) -> None:
    versions_now["transformers"] = "4.57.3"
    left = Left((_install(tmp_path), "pip install transformers==4.57.3"))

    record = json.loads((_written(tmp_path, left) / ENVIRONMENT_FILE).read_text(encoding="utf-8"))

    assert record["distributions"] == {"sglang": "0.5.9", "tokenizers": "0.22.0", "transformers": "4.57.3"}


def test_a_setup_command_that_held_a_credential_is_named_and_not_written(tmp_path: Path) -> None:
    directory = _written(tmp_path, Left((SECRET,)))

    script = (directory / REBUILD_FILE).read_text(encoding="utf-8")
    assert "hunter2" not in script and "pypi.internal.test" not in script
    assert "# not written, it held a credential: pip install --index-url <index_url> demo==1.0" in script
    assert "run it by hand" in script


def test_the_script_puts_the_files_back_and_exits_as_the_check_does(tmp_path: Path) -> None:
    target = tmp_path / "tree" / "template.json"
    target.parent.mkdir()
    target.write_text("delivered", encoding="utf-8")
    directory = _written(tmp_path, Left((), (target,)))
    target.unlink()
    checker = tmp_path / "python"
    checker.write_text('#!/bin/sh\necho "$@" > "$(dirname "$0")/asked"\nexit 1\n', encoding="utf-8")
    checker.chmod(0o755)

    done = subprocess.run(
        ["bash", str(directory / REBUILD_FILE)], env={**os.environ, "PYTHON": str(checker)}, check=False
    )

    assert done.returncode == 1 and target.read_text(encoding="utf-8") == "delivered"
    asked = (tmp_path / "asked").read_text(encoding="utf-8").split()
    assert asked == ["-m", "hyperloom_multibranch.enablement.environment", str(directory / ENVIRONMENT_FILE)]


def _record(tmp_path: Path, **changes: object) -> Path:
    document = {**EnvironmentRecord("sglang", "/py", (), {"demo": "1.0"}, FACTS).to_document(), **changes}
    path = tmp_path / ENVIRONMENT_FILE
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


@pytest.fixture
def environment_now(monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    """What the check reads of this environment: ``demo``'s version and the stack's facts."""
    now: dict[str, object] = {"demo": "1.0", "facts": dict(FACTS)}

    def version(name: str) -> str:
        if now["demo"] is None:
            raise importlib.metadata.PackageNotFoundError(name)
        return str(now["demo"])

    def identity(framework: str) -> StackIdentity:
        if now["facts"] is None:
            raise StackProbeError("no hipcc is on PATH")
        return StackIdentity(framework, "0.5.9", now["facts"])  # type: ignore[arg-type]

    monkeypatch.setattr(environment.importlib.metadata, "version", version)
    monkeypatch.setattr(environment, "stack_identity", identity)
    return now


def test_the_check_passes_an_environment_that_shows_what_the_record_names(
    tmp_path: Path, environment_now: dict[str, object]
) -> None:
    assert environment.main([str(_record(tmp_path))]) == 0


@pytest.mark.parametrize(
    ("now", "said"),
    [
        ({"demo": "2.0"}, "demo is 2.0, recorded as 1.0"),
        ({"demo": None}, "demo is not installed, recorded as 1.0"),
        ({"facts": {**FACTS, "sglang.version": "0.5.0"}}, "stack fact sglang.version is '0.5.0', recorded as '0.5.9'"),
    ],
)
def test_the_check_exits_non_zero_naming_each_difference(
    tmp_path: Path, environment_now: dict[str, object], capsys: pytest.CaptureFixture[str], now: dict, said: str
) -> None:
    environment_now.update(now)

    assert environment.main([str(_record(tmp_path))]) == environment.EXIT_DIFFERENT
    assert said in capsys.readouterr().err


@pytest.mark.parametrize("unreadable", ["record", "stack"])
def test_a_record_or_a_stack_that_cannot_be_read_is_not_a_pass(
    tmp_path: Path, environment_now: dict[str, object], unreadable: str
) -> None:
    path = _record(tmp_path, schema="other/1") if unreadable == "record" else _record(tmp_path)
    environment_now["facts"] = None

    assert environment.main([str(path)]) == environment.EXIT_UNREADABLE
