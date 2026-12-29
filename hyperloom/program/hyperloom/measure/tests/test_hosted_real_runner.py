# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The hosted backend against the shipped runner flow in a local sandbox; only the GPU measurement is stubbed."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import subprocess
import sys
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from hyperloom.common.outside_facts.rule_pack import DEFAULT_PACK_PATH, PACK_ENV
from hyperloom.contracts.measurement import FailureClass
from hyperloom.measure import hosted
from hyperloom.measure.failures import FRAMEWORK_VERSION_MISMATCH, OUTPUT_TOO_LARGE
from hyperloom.measure.hosted_log import STATE_FINISHED
from hyperloom.measure.hosted_logs import PREFIX
from hyperloom.measure.local_templates import launch_env
from hyperloom.measure.runner.cache_layout import CACHE_ENV
from hyperloom.measure.runner.tools import INFERENCEX_STORE, TOOL_CHECKOUTS_DIR
from hyperloom.measure.tests.bundle_factory import STAGING, base_launch, stage_into
from hyperloom.measure.returncodes import HOSTED_INFRA_FAILURE_RC, HOSTED_RESULT_REJECTED_RC, HOSTED_SPEC_REJECTED_RC
from hyperloom.measure.socket import SessionFacts
from hyperloom.measure.spec import MeasurementSpec
from hyperloom.measure.tests.gpu_free_host import IDLE_CARDS_PYTHON
from hyperloom.measure.tests.hosted_fixtures import Rig, make_call, make_rig
from hyperloom.measure.tests.rule_pack_fixtures import identity_of, other_pack
from hyperloom.sandbox.local import LocalTemplate

REAL_RUNNER = (*IDLE_CARDS_PYTHON, "-m", "hyperloom.measure.tests.real_runner_entry")
#: The shipped command line, with the sandbox's own directories: the local sandbox maps nothing, it only sets the root.
#: ``"$0" "$@"`` is the interpreter: one that runs the runner on an idle machine of its own (:data:`IDLE_CARDS_PYTHON`).
RUNNER_CLI = (
    "/bin/sh",
    "-c",
    'exec "$0" "$@" -m hyperloom.measure.runner run --in "$HYPERLOOM_SANDBOX_ROOT/in"'
    ' --out "$HYPERLOOM_SANDBOX_ROOT/out" --scratch "$HYPERLOOM_SANDBOX_ROOT/work/scratch" --spec-wait-sec 60',
    *IDLE_CARDS_PYTHON,
)
MARKER = b"MARKED = True\n"
#: The version of the package the overlay is laid over, as a compile on this interpreter records it.
PYYAML_VERSION = importlib.metadata.version("PyYAML")


def _git_repo(path: Path) -> str:
    """A tiny repository with the file the runner checks for in an InferenceX checkout; returns its commit."""
    (path / "benchmarks").mkdir(parents=True)
    (path / "benchmarks" / "benchmark_lib.sh").write_text("# stand-in\n")
    env = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"}
    for args in (["init", "-q"], ["add", "."], ["commit", "-q", "-m", "x"]):
        subprocess.run(["git", *args], cwd=path, check=True, env={**env, "PATH": "/usr/bin:/bin"})
    return _head(path)


def _head(repo: Path) -> str:
    done = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True, text=True)
    return done.stdout.strip()


def _call(tmp: Path, **overrides: Any):
    """A call whose frozen base is measured with the rig's InferenceX repository, the commit its sheet then names."""
    base = base_launch()
    base = replace(base, client=replace(base.client, commit=_head(tmp / "inferencex")))
    return make_call(tmp, session_facts=SessionFacts(staging=STAGING, base_launch=base), **overrides)


class _Environment:
    """What a compiled environment hands the sheet: one root that adds a file to the installed ``yaml`` package, compiled
    against ``version`` of it."""

    def __init__(self, blob_sha: str, blob_root: Path, version: str = PYYAML_VERSION) -> None:
        self.attachments = ()
        self._doc = {
            "roots": [
                {
                    "id": "yaml",
                    "kind": "package",
                    "import_name": "yaml",
                    "dist": {"name": "PyYAML", "version": version},
                    "entries": [
                        {"path": "_hl_marker.py", "op": "upsert", "blob": f"sha256:{blob_sha}", "mode": "0644"}
                    ],
                }
            ],
            "runtime": None,
            "blob_root": str(blob_root),
        }

    def to_document(self) -> dict:
        return self._doc


def _rigs(tmp_path: Path, command: tuple[str, ...]):
    """A factory of rigs over the runner ``command``: ``envs`` are added to the template's, ``config`` to the backend's."""
    repo = tmp_path / "inferencex"
    _git_repo(repo)
    runner_cache = stage_into(tmp_path / "runner-cache").parents[1]
    built: list[Rig] = []

    def make(*, envs: Mapping[str, str] | None = None, config: Mapping[str, Any] | None = None, **spec) -> Rig:
        template = LocalTemplate(
            "runner-1",
            "measurement",
            command=command,
            gpus=1,
            sealed=True,
            signing=True,
            envs={**launch_env(), "INFERENCEX_REPO": str(repo), CACHE_ENV: str(runner_cache), **(envs or {})},
        )
        r = make_rig(
            tmp_path,
            templates=[template],
            spec=spec,
            poll_interval_sec=0.1,
            **(config or {}),
        )
        built.append(r)
        return r

    yield make
    for r in built:
        r.backend.close()
        r.provider.close()


@pytest.fixture
def real(tmp_path: Path):
    """The shipped runner flow with the GPU measurement stubbed."""
    yield from _rigs(tmp_path, REAL_RUNNER)


@pytest.fixture
def real_cli(tmp_path: Path):
    """The shipped command line, exactly as a local runner template starts it."""
    yield from _rigs(tmp_path, RUNNER_CLI)


def _point(tmp: Path, **envs: str) -> Path:
    lines = [
        "benchmark:",
        "  model: /nonexistent/model",
        "  framework: sglang",
        "  envs:",
        "    TP: '1'",
        "    RUN_EVAL: 'false'",
    ]
    lines += [f"    {key}: '{value}'" for key, value in envs.items()]
    path = tmp / "real.yaml"
    path.write_text("\n".join(lines) + "\n")
    return path


def test_the_shipped_runner_flow_produces_a_result_the_backend_accepts(real, tmp_path) -> None:
    r = real()
    call = _call(tmp_path, point=_point(tmp_path), timeout_sec=120)
    outcome = r.backend.run_test(call)
    assert outcome.returncode == 0, outcome.stderr
    assert outcome.failure_class is None
    record = r.backend.journal.latest("req-1")
    assert record.state == STATE_FINISHED and record.extra["verified"] is True
    seen = json.loads((call.output_dir / "point_seen.json").read_text())
    envs = seen["benchmark"]["envs"]
    assert envs["ROCR_VISIBLE_DEVICES"] == "0", "the rewritten point carries this sandbox's cards"
    inferencex = seen["benchmark"]["inferencex_path"]
    assert inferencex.endswith("InferenceX-" + _head(tmp_path / "inferencex"))
    assert not inferencex.startswith(str(tmp_path / "runner-cache")), "the test runs its own tree"
    assert not (tmp_path / "runner-cache" / TOOL_CHECKOUTS_DIR / INFERENCEX_STORE).exists(), (
        "the sandbox never writes the runner cache"
    )
    assert [x.phase for x in outcome.rounds] == ["measure"]
    assert outcome.rounds[0].output_dir == call.output_dir / "suite_run_0"
    assert (outcome.sandbox.gpu_ids, outcome.sandbox.node_name) == ((0,), "node-a")


def _entries(root: Path) -> dict[str, tuple[int, int, str]]:
    """Every entry below ``root`` by relative path: its mode, when it was last written and, for a file, its sha256."""
    found = {}
    for path in sorted(root.rglob("*")):
        status = path.lstat()
        content = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() and not path.is_symlink() else ""
        found[str(path.relative_to(root))] = (status.st_mode, status.st_mtime_ns, content)
    return found


def test_a_test_leaves_the_runner_cache_as_it_found_it(real, tmp_path) -> None:
    """The cache is every test's of this host: what one test wrote there, the next would run."""
    r = real()
    before = _entries(tmp_path / "runner-cache")
    assert before, "the rig publishes a staging there"

    outcome = r.backend.run_test(_call(tmp_path, point=_point(tmp_path), timeout_sec=120))

    assert outcome.returncode == 0, outcome.stderr
    assert _entries(tmp_path / "runner-cache") == before


def test_a_rebuilt_framework_is_what_the_server_would_import(real, tmp_path) -> None:
    r = real()
    blob = r.config.spec.blobs.put(MARKER)
    environment = _Environment(blob, r.config.spec.blobs.root)
    call = _call(
        tmp_path,
        point=_point(tmp_path, HYPERLOOM_FRAMEWORK_PYTHON=sys.executable),
        timeout_sec=120,
        environment=environment,
    )
    outcome = r.backend.run_test(call)
    assert outcome.returncode == 0, outcome.stderr
    assert (call.output_dir / "import_probe.txt").read_text() == "True", "the overlay file is in the imported package"
    pythonpath = json.loads((call.output_dir / "point_seen.json").read_text())["benchmark"]["envs"]["PYTHONPATH"]
    assert pythonpath.split(":")[0].endswith("farm/site"), "the farm is first on the server's import path"


def test_files_compiled_against_another_framework_version_are_refused_as_infra_before_anything_is_laid(
    real, tmp_path
) -> None:
    r = real()
    blob = r.config.spec.blobs.put(MARKER)
    environment = _Environment(blob, r.config.spec.blobs.root, version="0.0.1")
    call = _call(
        tmp_path,
        point=_point(tmp_path, HYPERLOOM_FRAMEWORK_PYTHON=sys.executable),
        timeout_sec=120,
        environment=environment,
    )
    outcome = r.backend.run_test(call)
    assert outcome.returncode != 0
    assert (outcome.failure_class, outcome.failure_reason) == (FailureClass.INFRA, FRAMEWORK_VERSION_MISMATCH)
    assert "PyYAML 0.0.1" in outcome.stderr and f"PyYAML {PYYAML_VERSION}" in outcome.stderr, outcome.stderr
    assert not (call.output_dir / "point_seen.json").exists(), "no server is launched over the mixed framework"


def test_an_output_larger_than_the_result_may_carry_is_an_infrastructure_failure_not_a_refused_result(
    real, tmp_path
) -> None:
    """The test succeeded, so none of its files is left out to fit: the runner signs no result of it."""
    r = real(max_total_bytes=1)
    call = _call(tmp_path, point=_point(tmp_path), timeout_sec=120)
    outcome = r.backend.run_test(call)
    assert (outcome.failure_class, outcome.failure_reason) == (FailureClass.INFRA, OUTPUT_TOO_LARGE)
    assert outcome.returncode == HOSTED_INFRA_FAILURE_RC
    assert outcome.stderr.startswith(f"{OUTPUT_TOO_LARGE}: the output exceeds 1 bytes"), outcome.stderr


@pytest.mark.parametrize("fixture", ["real", "real_cli"])
def test_a_sheet_the_real_runner_refuses_is_a_refused_sheet_not_a_failed_candidate(
    fixture, request, tmp_path, monkeypatch
) -> None:
    r = request.getfixturevalue(fixture)()
    built = hosted.build_spec

    def unknown_framework(*args: Any, **kwargs: Any) -> MeasurementSpec:
        """The sheet the backend writes names a framework inference_suite does not run, which only the runner refuses."""
        document = built(*args, **kwargs).to_document()
        text = document["config"][0]["yaml"].replace("framework: sglang", "framework: nonesuch")
        assert "framework: nonesuch" in text
        document["config"] = [{"yaml": text, "sha256": hashlib.sha256(text.encode()).hexdigest()}]
        return MeasurementSpec.from_document(document)

    monkeypatch.setattr(hosted, "build_spec", unknown_framework)
    call = _call(tmp_path, point=_point(tmp_path), timeout_sec=120)
    outcome = r.backend.run_test(call)
    assert outcome.returncode == HOSTED_SPEC_REJECTED_RC
    assert outcome.failure_class is None
    assert "spec_rejected" in outcome.stderr and "is no framework" in outcome.stderr
    assert r.provider.find({}, role="measurement") == [], "the sandbox is closed after the refusal"


# -- the rule pack: the runner of a sandbox proves which pack it read, and a result of a pack the session did not read is
# refused. The local sandbox starts from an emptied environment; only the template names the pack, as the toolbox's
# template does for the pack its session reads.

REFERENCE = identity_of(DEFAULT_PACK_PATH)


def _recorded(rig: Rig) -> dict:
    """The rule pack the archived, signed manifest says the runner read."""
    manifest = json.loads((Path(rig.record_archive("req-1")) / "manifest.json").read_text(encoding="utf-8"))
    return manifest["runner"]["rule_pack"]


def _run(rig: Rig, tmp_path: Path):
    call = _call(tmp_path, point=_point(tmp_path), timeout_sec=120)
    return call, rig.backend.run_test(call)


def test_a_runner_reads_the_pack_its_template_names_and_records_its_identity(real, tmp_path: Path) -> None:
    named = identity_of(other_pack(tmp_path))
    assert named != REFERENCE
    rig = real(envs={PACK_ENV: str(tmp_path / "other-pack.yaml")}, config={"rule_pack_digest": named["digest"]})
    _, outcome = _run(rig, tmp_path)
    assert outcome.returncode == 0, outcome.stderr
    assert rig.backend.journal.latest("req-1").extra["verified"] is True
    assert _recorded(rig) == named


def test_a_session_that_names_no_pack_runs_the_reference_pack_on_both_sides(real, tmp_path: Path) -> None:
    rig = real(config={"rule_pack_digest": REFERENCE["digest"]})
    _, outcome = _run(rig, tmp_path)
    assert outcome.returncode == 0, outcome.stderr
    assert rig.backend.journal.latest("req-1").extra["verified"] is True
    assert _recorded(rig) == REFERENCE


def test_a_runner_that_did_not_get_the_sessions_pack_is_refused_not_measured_with_another(real, tmp_path: Path) -> None:
    """The failure this guards: the session names a pack, the sandbox's environment does not, the runner reads the
    reference one and every classification of the test follows other facts than the manifest of the session records."""
    named = identity_of(other_pack(tmp_path))
    rig = real(config={"rule_pack_digest": named["digest"]})
    call, outcome = _run(rig, tmp_path)
    assert outcome.returncode == HOSTED_RESULT_REJECTED_RC
    assert outcome.failure_class is None and outcome.failure_reason == "result_rejected"
    assert "(rule_pack_mismatch)" in outcome.stderr and named["digest"] in outcome.stderr, outcome.stderr
    assert REFERENCE["digest"] in outcome.stderr
    record = rig.backend.journal.latest("req-1")
    assert record.extra["verdict"] == "result_rejected" and record.extra["reject"] == "rule_pack_mismatch"
    assert "verified" not in record.extra
    landed = (
        [x.name for x in call.output_dir.iterdir() if not x.name.startswith(PREFIX)] if call.output_dir.exists() else []
    )
    assert landed == [], "nothing landed; only the runner logs a refused attempt keeps"
    assert not (tmp_path / "archive").exists() or not any((tmp_path / "archive").iterdir()), "nothing was archived"


def test_a_backend_that_names_no_pack_digest_accepts_the_pack_the_runner_read(real, tmp_path: Path) -> None:
    named = identity_of(other_pack(tmp_path))
    rig = real(envs={PACK_ENV: str(tmp_path / "other-pack.yaml")})
    _, outcome = _run(rig, tmp_path)
    assert outcome.returncode == 0, outcome.stderr
    assert _recorded(rig) == named
