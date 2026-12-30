# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What the native builds write and say, word for word: the files a host's setup leaves, the refusals of a
configuration that cannot be used, and what a test waiting for a build is told when the build cannot end well."""

from __future__ import annotations

import json
import shlex
from pathlib import Path

import pytest

from hyperloom.contracts.blackboard.records import BuildNotice
from hyperloom.contracts.blackboard.vocab import BuildOutcome
from hyperloom.contracts.measurement import BuildCharge, BuildPayment, FailureClass, TestKind, TestResult, Validity
from hyperloom.contracts.toolbox import RejectionCode, RequestRejected
from hyperloom.measure import signing
from hyperloom.measure.compile import LocalBlobStore
from hyperloom.measure.jit.native.config import BuildStoreConfigError
from hyperloom.measure.jit.native.key import BuildInputs
from hyperloom.measure.jit.native.trust import BuildRefused, Refusal
from hyperloom.measure.runner.native.service import Ensured
from hyperloom.measure.signing import SigningError
from hyperloom.toolbox import native_builds as native_builds_module
from hyperloom.toolbox.build_setup import BuildSetup, set_up
from hyperloom.toolbox.native_builds import named_commits, native_builds
from hyperloom.toolbox.pending_builds import (
    BuildEnd,
    BuildHooks,
    PendingBuilds,
    build_failure_result,
    longest_test_seconds,
    median_test_seconds,
)
from hyperloom.toolbox.submission_log import LogEntry
from hyperloom.toolbox.tests import test_build_setup
from hyperloom.toolbox.tests.fake_builds import FakeBuildDriver
from hyperloom.toolbox.tests.test_native_builds import IMAGE, REQUEST, Hooks, _configured

#: The fake image of ``test_build_setup``, which these tests take as a fixture.
image = test_build_setup.image
KERNEL = "sgl_kernel"


# --- what a host's setup leaves ---------------------------------------------------------------------------------------


def test_the_setup_writes_these_files_and_says_these_lines(tmp_path: Path, image: tuple[Path, str]) -> None:
    image_root, ref = image
    root = tmp_path / "build root"
    setup = BuildSetup(
        root,
        image_root,
        "gfx950",
        "/opt/venv/bin/python3",
        builder_image="sha256:" + "a" * 64,
        sglang_repo=str(tmp_path / "sgl-workspace" / "sglang"),
        cmake_args=("-DGGML_X=ON", "-DX_DIR=/opt/a b"),
        dep_prefix="/opt/dep",
    )

    done = set_up(setup)

    assert done == [
        f"store {root / 'store'}",
        f"signing key {root / 'signing.pem'}: created",
        f"trust file {root / 'trust.json'}: created",
        f"sgl_kernel checkout of {ref}: created",
        f"environment {root / 'build.env'}",
    ]
    exported = {
        "HYPERLOOM_BUILD_STORE": str(root / "store"),
        "HYPERLOOM_BUILD_TRUST": str(root / "trust.json"),
        "HYPERLOOM_BUILD_SIGNING_KEY": str(root / "signing.pem"),
        "HYPERLOOM_BUILD_SOURCES": str(root / "sources"),
        "HYPERLOOM_BUILD_IMAGE_ROOT": str(image_root),
        "HYPERLOOM_BUILD_GFX": "gfx950",
        "HYPERLOOM_BUILD_PYTHON": "/opt/venv/bin/python3",
        "HYPERLOOM_BUILDER_IMAGE": "sha256:" + "a" * 64,
        "HYPERLOOM_BUILD_SGLANG_REF": ref,
        "HYPERLOOM_BUILD_CMAKE_ARGS": "-DGGML_X=ON '-DX_DIR=/opt/a b'",
        "HYPERLOOM_BUILD_DEP_PREFIX": "/opt/dep",
    }
    lines = [f"export {name}={shlex.quote(value)}" for name, value in exported.items()]
    assert (root / "build.env").read_text() == (
        "# Native builds of the toolbox (python -m hyperloom.toolbox.build_setup).\n" + "\n".join(lines) + "\n"
    )
    public = signing.public_key_pem(signing.load_private_key(root / "signing.pem"))
    trust = {"keys": [{"public_key_pem": public, "epoch": 1}], "min_epoch": 1}
    assert (root / "trust.json").read_text() == json.dumps(trust, indent=2) + "\n"
    assert sorted(path.name for path in root.iterdir()) == [
        "build.env",
        "signing.pem",
        "sources",
        "store",
        "trust.json",
    ]


# --- a configuration that cannot be used ------------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def ready_host(monkeypatch: pytest.MonkeyPatch) -> None:
    """The host checks pass here (test_build_preflight has them)."""
    monkeypatch.setattr(native_builds_module, "build_preflight", lambda site: [])


def _refusal(environ: dict[str, str], tmp_path: Path) -> str:
    with pytest.raises(BuildStoreConfigError) as refused:
        native_builds(environ, LocalBlobStore(tmp_path / "blobs"), IMAGE)
    return str(refused.value)


def test_each_configuration_that_cannot_be_used_is_refused_in_these_words(tmp_path: Path) -> None:
    environ = _configured(tmp_path)
    key = Path(environ["HYPERLOOM_BUILD_SIGNING_KEY"])

    assert _refusal({**environ, "HYPERLOOM_BUILD_GFX": " "}, tmp_path) == (
        "the native build store is configured and HYPERLOOM_BUILD_GFX is not set"
    )
    assert _refusal({**environ, "HYPERLOOM_BUILD_CMAKE_ARGS": "'-DX=1"}, tmp_path) == (
        "HYPERLOOM_BUILD_CMAKE_ARGS: No closing quotation"
    )
    assert _refusal({**environ, "HYPERLOOM_BUILD_SGLANG_REF": "0123abc"}, tmp_path) == (
        "HYPERLOOM_BUILD_SGLANG_REF must be a full lowercase commit id"
    )
    assert _refusal({**environ, "HYPERLOOM_BUILD_SIGNING_KEY": str(tmp_path / "absent")}, tmp_path) == (
        "HYPERLOOM_BUILD_SIGNING_KEY cannot be used: FileNotFoundError"
    )
    key.write_bytes(b"not a key")  # a file that holds no key is refused by the signing module's own error
    with pytest.raises(SigningError, match="^the signing key file is not an unencrypted PEM private key$"):
        native_builds(environ, LocalBlobStore(tmp_path / "blobs"), IMAGE)


def test_the_commit_the_setup_was_told_is_the_components_when_it_is_a_full_commit_id() -> None:
    assert named_commits({"HYPERLOOM_BUILD_SGLANG_REF": f" {'1' * 40} "}) == {"sgl_kernel": "1" * 40}
    assert named_commits({"HYPERLOOM_BUILD_SGLANG_REF": " "}) == {}


def test_the_service_builds_for_the_image_digest_the_session_names_with_the_defaults_for_what_is_unset(
    tmp_path: Path,
) -> None:
    environ = {**_configured(tmp_path), "HYPERLOOM_BUILDER_IMAGE": " sha256:builder ", "HYPERLOOM_BUILD_CPUS": " 0 "}

    named = native_builds(environ, LocalBlobStore(tmp_path / "blobs"), f"registry.invalid/fw@{IMAGE}")
    plain = native_builds(_configured(tmp_path), LocalBlobStore(tmp_path / "blobs"), IMAGE)

    assert named is not None and plain is not None
    machine = named.session.planner.site.machine
    assert (machine.image_digest, machine.builder_image_digest, machine.gfx_arch, machine.python) == (
        IMAGE,
        "sha256:builder",
        "gfx942",
        "python3",
    )
    site = plain.session.planner.site
    assert (site.sources, site.image_root, site.commits) == (tmp_path / "sources", tmp_path / "image", {})
    assert (plain.reads, named.session.planner.site.build_cpus, site.build_cpus) == ((), "0", "")


# --- a test waiting for a build ---------------------------------------------------------------------------------------


class _Failing(FakeBuildDriver):
    """A store whose builds end as ``error``."""

    def __init__(self, error: Exception) -> None:
        super().__init__(eta=34.0)
        self.error = error

    async def ensure(self, inputs: BuildInputs) -> Ensured:
        raise self.error


async def _ended(error: Exception) -> tuple[BuildEnd, PendingBuilds, list[object]]:
    driver, hooks, notices = _Failing(error), Hooks(), []
    driver.need(lambda request: True, KERNEL, "stack-a")
    told = hooks.hooks()

    async def notify(notice: object) -> None:
        notices.append(notice)

    builds = PendingBuilds(driver, BuildHooks(told.ready, told.ended, notify), max_infra_retries=0, retry_seconds=0.0)
    assert builds.wait("r1", builds.plan(REQUEST, None))
    await builds.settle()
    ((request_id, end),) = hooks.ended
    assert request_id == "r1" and hooks.ready == []
    return end, builds, notices


async def test_a_build_the_store_refuses_or_the_machine_fails_ends_its_test_in_these_words() -> None:
    refused, builds, notices = await _ended(BuildRefused(Refusal.BAD_SIGNATURE, "manifest.sig does not verify"))
    assert refused == BuildEnd(
        FailureClass.INFRA, "the build store refused sgl_kernel: bad_signature: manifest.sig does not verify"
    )
    key = FakeBuildDriver().need(lambda request: True, KERNEL, "stack-a").key
    assert notices == [] and builds.charges("r1") == (BuildCharge(key, KERNEL, 0.0, BuildPayment.REUSED),)

    failed, _, notices = await _ended(OSError("disk full"))
    assert failed == BuildEnd(
        FailureClass.INFRA, "the sgl_kernel build failed 1 times for the machine: OSError: disk full"
    )
    assert notices == [BuildNotice("r1", key, KERNEL, BuildOutcome.FAILED, "OSError: disk full")]


def test_the_result_of_a_test_its_builds_ended_says_whose_failure_it_is() -> None:
    charges = (BuildCharge("k" * 64, KERNEL, 120.0, BuildPayment.PAID),)
    compile_error = BuildEnd(FailureClass.CANDIDATE, "compile_error: sgl_kernel kkkkkkkkkkkk: act.cu:2: error: stop")
    machine = BuildEnd(FailureClass.INFRA, "the sgl_kernel build failed 3 times for the machine: OSError: disk full")

    assert build_failure_result("r1", compile_error, charges) == TestResult(
        request_id="r1",
        validity=Validity.CANDIDATE_FAILED,
        failure_class=FailureClass.CANDIDATE,
        failure_reason=compile_error.reason,
        builds=charges,
    )
    assert build_failure_result("r2", machine, ()) == TestResult(
        request_id="r2",
        validity=Validity.MEASUREMENT_FAILED,
        failure_class=FailureClass.INFRA,
        failure_reason=machine.reason,
        builds=(),
    )


def test_a_deadline_refusal_names_the_build_its_estimate_the_test_and_how_late_it_would_end() -> None:
    driver = FakeBuildDriver(eta=34.0)
    driver.need(lambda request: True, KERNEL, "stack-a")
    builds = PendingBuilds(driver, Hooks().hooks(), max_infra_retries=0, retry_seconds=0.0)
    needs = builds.plan(REQUEST, None)

    with pytest.raises(RequestRejected) as build_late:
        builds.check_deadline(needs, 1000.0, 600.0, 500.0)
    with pytest.raises(RequestRejected) as test_late:
        builds.check_deadline((), 1000.0, 600.0, 500.0)
    builds.check_deadline((), 1000.0, 0.0, 5000.0)
    builds.check_deadline(needs, 1000.0, 0.0, 966.0)

    assert (build_late.value.reason, build_late.value.code) == (
        "the sgl_kernel build (eta 34 s) and one test (600 s) would end 134 s after the branch's deadline 1000",
        RejectionCode.BUILD_AFTER_DEADLINE,
    )
    assert (test_late.value.reason, test_late.value.code) == (
        "one test (600 s) would end 100 s after the branch's deadline 1000",
        RejectionCode.TEST_AFTER_DEADLINE,
    )


def _entry(kind: str, started: object, finished: object, validity: str = "succeeded") -> LogEntry:
    result = {"started_at": started, "finished_at": finished, "validity": validity}
    return LogEntry("r", "b1", 1, {"kind": kind}, 0, 0.0, {"result": result})


def test_how_long_a_test_takes_is_read_from_the_finished_tests_of_the_submit_log() -> None:
    entries = [
        _entry("test", 0.0, 100.0),
        _entry("test", 0.0, 300.0, "candidate_failed"),
        _entry("test", 10, 210),
        _entry("profile", 0.0, 900.0),
        _entry("test", 50.0, 10.0),
        _entry("test", None, 10.0),
        LogEntry("r", "b1", 1, {"kind": "test"}, 0, 0.0, {"withdrawal": "late"}),
        LogEntry("r", "b1", 1, {"kind": "test"}, 0, 0.0),
    ]

    assert median_test_seconds(entries, TestKind.TEST) == 200.0
    assert median_test_seconds(entries, TestKind.ACCURACY) == 0.0
    assert longest_test_seconds(entries, TestKind.TEST) == 200.0, "a test that failed says nothing"
    assert longest_test_seconds(entries, TestKind.ACCURACY) == 900.0, "a kind without history takes the longest test"
    assert longest_test_seconds(entries[1:2], TestKind.TEST) == 0.0
