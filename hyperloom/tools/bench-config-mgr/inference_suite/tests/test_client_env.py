# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Contract of the client environments: the pinned build and each lock's files by hash, installed relocatably, and
their normalised identity read back from what was installed."""

from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path

import pytest
from packaging.requirements import Requirement

from hyperloom_common.checkout import checkout_root
from inference_suite import client_env
from inference_suite.client_env import (
    CLIENT_PYTHON,
    INPUT_ARCHIVE,
    INPUT_WHEELS,
    LM_EVAL_CLIENT,
    LM_EVAL_PYTHON,
    LM_EVAL_RECORD,
    ClientEnvError,
    client_identity,
    fetch_inputs,
    install,
    read_lock,
    staged_files,
)
from inference_suite.contracts.normalised import canonical_name
from inference_suite.pins import AGENTX_PYTHON_BUILD, INFERENCEX_CLIENT_COMMIT, LM_EVAL_REQUIREMENT, LM_EVAL_VERSION
from inference_suite.tests.client_env_fakes import LM_EVAL_WHEELS, VERSION, WHEELS, FakeClient

try:  # tomllib is stdlib from 3.11; the ``ci`` extra pins tomli for 3.10.
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - exercised only on py3.10
    import tomli as tomllib  # type: ignore[no-redef]


@pytest.fixture
def fake(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeClient:
    return FakeClient(tmp_path, monkeypatch)


def _inputs(tmp_path: Path) -> Path:
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    fetch_inputs(inputs)
    return inputs


def _installed_root(tmp_path: Path) -> Path:
    root = tmp_path / "root"
    root.mkdir()
    install(_inputs(tmp_path), root)
    return root


def test_fetch_downloads_the_pinned_build_once_and_the_files_of_both_locks_by_hash(fake, tmp_path) -> None:
    inputs = _inputs(tmp_path)
    assert fake.downloads == [fake.build.url]
    assert hashlib.sha256((inputs / INPUT_ARCHIVE).read_bytes()).hexdigest() == fake.build.sha256
    assert {tuple(path.name.split("-")[:2]) for path in (inputs / INPUT_WHEELS).iterdir()} == {
        (name.replace("-", "_"), version) for wheels in (WHEELS, LM_EVAL_WHEELS) for name, version in wheels.items()
    }


def test_fetch_refuses_a_build_whose_sha256_is_not_the_pin(fake, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(fake, "archive", fake.archive + b"tampered")
    with pytest.raises(ClientEnvError, match="pinned at"):
        _inputs(tmp_path)


def test_fetch_refuses_a_wheel_off_the_lock_hash(fake, tmp_path) -> None:
    next(fake.index.glob("aiohttp-*")).write_bytes(b"another aiohttp")
    with pytest.raises(ClientEnvError, match="downloading the wheels"):
        _inputs(tmp_path)


def test_install_fetches_nothing_and_the_environment_runs_after_its_directory_is_renamed(fake, tmp_path) -> None:
    inputs = _inputs(tmp_path)
    root = tmp_path / ".staging-x"
    root.mkdir()
    install(inputs, root)
    assert fake.downloads == [fake.build.url]
    moved = tmp_path / "published"
    os.rename(root, moved)
    identity = client_identity(moved, INFERENCEX_CLIENT_COMMIT)
    assert {package.name: package.wheel_sha256 for package in identity.packages} == {
        **fake.lock_shas(),
        "lm-eval": fake.lm_eval_shas()["lm-eval"],
    }
    assert (identity.interpreter_version, identity.interpreter_sha256) == (VERSION, fake.build.sha256)
    assert "pip" not in {package.name for package in identity.packages}
    assert (moved / CLIENT_PYTHON).is_file()
    assert {path.relative_to(moved).as_posix() for path in staged_files(moved)} >= {
        CLIENT_PYTHON,
        client_env.AGENTX_CLIENT.build_file,
        LM_EVAL_PYTHON,
        LM_EVAL_CLIENT.build_file,
        LM_EVAL_CLIENT.staged_lock,
        LM_EVAL_RECORD,
    }


def test_each_client_has_its_own_version_of_a_distribution_both_pin(fake, tmp_path) -> None:
    root = _installed_root(tmp_path)

    held = {
        client.directory: sorted(path.name for path in (root / client.site_packages).glob("datasets-*"))
        for client in (client_env.AGENTX_CLIENT, client_env.LM_EVAL_CLIENT)
    }

    assert held == {
        "agentx-python": [f"datasets-{WHEELS['datasets']}.dist-info"],
        "lm-eval-python": [f"datasets-{LM_EVAL_WHEELS['datasets']}.dist-info"],
    }


@pytest.mark.parametrize(
    ("wheel", "client"),
    [(f"datasets-{WHEELS['datasets']}-*", "AgentX client"), (f"datasets-{LM_EVAL_WHEELS['datasets']}-*", "lm-eval")],
)
def test_install_refuses_inputs_without_a_wheel_a_lock_pins(fake, tmp_path, wheel, client) -> None:
    inputs = _inputs(tmp_path)
    next((inputs / INPUT_WHEELS).glob(wheel)).unlink()
    root = tmp_path / "root"
    root.mkdir()
    with pytest.raises(ClientEnvError, match=f"installing the {client}"):
        install(inputs, root)


def test_only_the_named_distributions_may_come_as_a_source_archive(fake, tmp_path, monkeypatch) -> None:
    ran: list[list[str]] = []
    real = subprocess.run
    monkeypatch.setattr(subprocess, "run", lambda argv, **options: (ran.append(list(argv)), real(argv, **options))[1])
    _installed_root(tmp_path)

    sources = {
        argv[argv.index("-r") + 1]: [option for option in argv if option.startswith("--no-binary")]
        for argv in ran
        if "download" in argv
    }

    assert sources == {
        str(fake.lock): [],
        str(fake.lm_eval_lock): ["--no-binary=rouge-score,sqlitedict,word2number"],
    }
    assert all("--only-binary=:all:" in argv and "--no-deps" in argv for argv in ran if "-r" in argv)


def test_a_build_of_another_python_version_is_refused(tmp_path, monkeypatch) -> None:
    FakeClient(tmp_path, monkeypatch, version="3.12.14")
    with pytest.raises(ClientEnvError, match="3.12.14"):
        _inputs(tmp_path)


@pytest.mark.parametrize("environment", ["agentx-python", "lm-eval-python"])
def test_identity_refuses_an_environment_that_is_not_its_lock(fake, tmp_path, environment) -> None:
    root = _installed_root(tmp_path)
    (root / environment / "lib/python3.12/site-packages/extra_pkg-1.0.dist-info").mkdir()
    with pytest.raises(ClientEnvError, match="extra-pkg"):
        client_identity(root, INFERENCEX_CLIENT_COMMIT)


def test_a_lock_line_that_is_not_a_hashed_pin_or_a_pin_twice_is_refused() -> None:
    sha = "a" * 64
    with pytest.raises(ClientEnvError, match="not name"):
        read_lock("aiohttp>=3\n")
    with pytest.raises(ClientEnvError, match="twice"):
        read_lock(f"aiohttp==1 --hash=sha256:{sha}\nAIOHTTP==1 --hash=sha256:{sha}\n")


def test_lock_regeneration_writes_each_resolved_wheel_by_hash_under_a_header_that_says_how(fake, tmp_path, capsys):
    requirements = tmp_path / "infx" / "bench" / "agentic" / "requirements.txt"
    requirements.parent.mkdir(parents=True)
    requirements.write_text("agentx-harness==1.0.13\n")
    assert client_env.main(["lock", "--requirements", str(requirements)]) == 0
    text = capsys.readouterr().out
    assert {pin.name: pin.sha256 for pin in read_lock(text)} == fake.lock_shas()
    assert "python -m inference_suite.client_env lock --requirements" in text


def test_the_lm_eval_lock_is_regenerated_from_its_pin_alone(fake, capsys) -> None:
    assert client_env.main(["lock", "--lm-eval"]) == 0
    text = capsys.readouterr().out
    assert {pin.name: pin.sha256 for pin in read_lock(text)} == fake.lm_eval_shas()
    assert LM_EVAL_REQUIREMENT in text and "python -m inference_suite.client_env lock --lm-eval" in text


def test_the_shipped_lock_pins_the_harness_with_one_wheel_hash_per_distribution() -> None:
    text = client_env.AGENTX_CLIENT.lock.read_text()
    pins = {pin.name: pin.version for pin in read_lock(text)}
    assert pins["agentx-harness"] == "1.0.13"
    assert "datasets" in pins
    assert AGENTX_PYTHON_BUILD.sha256 in text and INFERENCEX_CLIENT_COMMIT in text


def test_the_shipped_lm_eval_lock_pins_the_release_and_every_source_archive_it_names() -> None:
    text = LM_EVAL_CLIENT.lock.read_text()
    pins = {pin.name: pin.version for pin in read_lock(text)}
    assert pins["lm-eval"] == LM_EVAL_VERSION
    assert {*LM_EVAL_CLIENT.sdists, "setuptools", "tenacity"} <= set(pins), "setuptools builds the source archives"
    assert AGENTX_PYTHON_BUILD.sha256 in text and LM_EVAL_REQUIREMENT in text


def test_the_ci_extras_datasets_is_the_lm_eval_locks() -> None:
    """The datasets cache tests stand in for an eval; they load the version an eval loads."""
    root = checkout_root()
    if root is None:
        pytest.skip("pyproject.toml is in the source checkout only")
    extras = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]["optional-dependencies"]
    (datasets,) = [spec for spec in map(Requirement, extras["ci"]) if canonical_name(spec.name) == "datasets"]
    locked = {pin.name: pin.version for pin in read_lock(LM_EVAL_CLIENT.lock.read_text())}
    assert str(datasets.specifier) == f"=={locked['datasets']}"


def test_the_build_is_downloaded_with_a_user_agent_its_mirror_serves(tmp_path, monkeypatch) -> None:
    sent = []

    class _Response:
        def __enter__(self):
            return self

        def __exit__(self, *exc) -> None:
            return None

        def read(self, size: int = -1) -> bytes:
            return b""

    def urlopen(request, **_):
        sent.append(request)
        return _Response()

    monkeypatch.setattr(client_env.urllib.request, "urlopen", urlopen)
    client_env._download(AGENTX_PYTHON_BUILD.url, tmp_path / "build.tar.gz")

    (request,) = sent
    assert request.full_url == AGENTX_PYTHON_BUILD.url
    assert not request.get_header("User-agent", "Python-urllib").startswith("Python-urllib")
