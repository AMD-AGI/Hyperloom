# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The session's base launch is read through ``frozen_base``, which checks its digest and its client's pin; what a
leg freezes on shared storage is the group's to read, as the next leg may be another account of the group."""

from __future__ import annotations

import ast
import dataclasses
import json
import stat
from pathlib import Path

import pytest

from hyperloom.common.workspace import ENV_CURRENT_SESSION_DIR
from hyperloom.launch.server_pins import ServerPins
from hyperloom.launch.frozen_base import (
    BASE_LAUNCH_DIGEST_FILE,
    BASE_LAUNCH_FILE,
    BaseLaunchMismatch,
    FrozenBase,
    ServerBase,
    frozen_base,
    frozen_session_base,
    server_base_at,
    session_server_base,
)
from hyperloom_common.checkout import import_roots
from inference_suite import INFERENCEX_CLIENT_COMMIT
from inference_suite.contracts import ClientLaunch, GoldenAcceptance, GoldenCurve, Redacted, SourcePointLaunch

from ._frozen_base import freeze_base, freeze_session_base, session_base

#: The folders the packages are imported from: one, or several where a checkout keeps the packages apart.
_ROOTS = import_roots(Path(__file__).resolve().parents[2])
#: The packages the scan must reach, named here and not taken from the code that finds their folders.
_PACKAGES = ("hyperloom", "hyperloom_common", "hyperloom_kb", "inference_suite", "kernelforge")
_REFERENCE_FIELDS = {"reference_server_args", "reference_envs", "reference_launch_controls", "reference_model"}


def _modules():
    for root in _ROOTS:
        for path in sorted(root.rglob("*.py")):
            relative = path.relative_to(root)
            if "tests" not in relative.parts:
                yield relative, ast.parse(path.read_text(encoding="utf-8"))


def test_the_scan_reaches_every_first_party_package():
    """A scan that reads only some of the folders the packages are in passes on the packages it still sees."""
    missing = [name for name in _PACKAGES if not any((root / name / "__init__.py").is_file() for root in _ROOTS)]
    assert missing == [], f"the scan of {[str(root) for root in _ROOTS]} does not reach {missing}"


def _attribute_reads(tree: ast.AST, names: set[str]) -> list[int]:
    lines = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in names:
            lines.append(node.lineno)
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "getattr"
            and len(node.args) >= 2
            and isinstance(node.args[1], ast.Constant)
            and node.args[1].value in names
        ):
            lines.append(node.lineno)
    return lines


def test_no_module_reads_the_reference_fields():
    offenders = [
        f"{relative}:{line}" for relative, tree in _modules() for line in _attribute_reads(tree, _REFERENCE_FIELDS)
    ]
    assert offenders == []


@pytest.fixture
def session(tmp_path, monkeypatch) -> Path:
    monkeypatch.setenv(ENV_CURRENT_SESSION_DIR, str(tmp_path))
    return tmp_path


def test_a_session_that_froze_no_base_starts_from_nothing(session):
    assert session_server_base() == ServerBase()
    assert frozen_session_base() is None


def test_the_frozen_base_names_its_file_beside_the_launch_it_holds(session):
    base = freeze_session_base(session, args=("--kv-cache-dtype", "fp8_e4m3"))

    assert frozen_session_base() == FrozenBase(session / BASE_LAUNCH_FILE, base)


def test_the_server_base_carries_the_argv_and_the_env_a_launch_may_set(session):
    hidden = Redacted("a" * 64)
    freeze_session_base(
        session,
        args=("--kv-cache-dtype", "fp8_e4m3", "--speculative-config", '{"method":"mtp"}'),
        env={"SGLANG_USE_AITER": "1", "HF_TOKEN": hidden},
    )

    base = session_server_base()

    assert base.args == '--kv-cache-dtype fp8_e4m3 --speculative-config {"method":"mtp"}'
    assert dict(base.env) == {"SGLANG_USE_AITER": "1"}


def test_the_golden_layer_reaches_the_server_base_above_the_base(session):
    golden = GoldenAcceptance(
        value=3.48,
        method="match-expected",
        token_mode="real-draft-token",
        spec_method="EAGLE",
        draft_length=3,
        curve=GoldenCurve(repo="https://github.com/org/curves", commit="e" * 40, path="al.json", sha256="f" * 64),
        args=("--speculative-algorithm", "EAGLE"),
        env={"SGLANG_SIMULATE_ACC_LEN": "3.48"},
    )
    freeze_session_base(session, args=("--kv-cache-dtype", "fp8_e4m3"), env={"SGLANG_USE_AITER": "1"}, golden=golden)

    base = session_server_base()

    assert base.args == "--kv-cache-dtype fp8_e4m3 --speculative-algorithm EAGLE"
    assert dict(base.env) == {"SGLANG_USE_AITER": "1", "SGLANG_SIMULATE_ACC_LEN": "3.48"}


def test_every_plain_setting_of_the_base_reaches_the_server_whatever_its_name_says(session):
    golden = GoldenAcceptance(
        value=3.48,
        method="match-expected",
        token_mode="real-draft-token",
        spec_method="EAGLE",
        draft_length=3,
        curve=GoldenCurve(repo="https://github.com/org/curves", commit="e" * 40, path="al.json", sha256="f" * 64),
        args=("--speculative-algorithm", "EAGLE"),
        env={
            "SGLANG_SIMULATE_ACC_LEN": "3.48",
            "SGLANG_SIMULATE_ACC_METHOD": "match-expected",
            "SGLANG_SIMULATE_ACC_TOKEN_MODE": "real-draft-token",
        },
    )
    tuning = {
        "SGLANG_USE_AITER_FP8_PER_TOKEN": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "DEEPEP_COMBINE_TOKEN_BALANCED": "1",
    }
    freeze_session_base(session, env=tuning, golden=golden)

    assert dict(session_server_base().env) == {**tuning, **golden.env}


def test_a_base_file_the_session_did_not_record_is_refused(session):
    freeze_session_base(session, args=("--kv-cache-dtype", "fp8_e4m3"))
    other = session_base(args=("--kv-cache-dtype", "auto"))
    (session / BASE_LAUNCH_FILE).write_text(json.dumps(other.to_document()), encoding="utf-8")

    with pytest.raises(BaseLaunchMismatch, match=other.digest()):
        session_server_base()
    with pytest.raises(BaseLaunchMismatch, match=other.digest()):
        frozen_session_base()


def test_a_recorded_base_whose_file_is_gone_is_refused(session):
    freeze_session_base(session)
    (session / BASE_LAUNCH_FILE).unlink()

    with pytest.raises(BaseLaunchMismatch, match="no file"):
        session_server_base()


def test_a_base_file_in_a_session_that_recorded_none_is_refused_as_another_releases_session(session):
    freeze_session_base(session)
    (session / BASE_LAUNCH_DIGEST_FILE).unlink()

    with pytest.raises(
        BaseLaunchMismatch, match="recorded \\(none\\).*another Hyperloom release or tree wrote this session"
    ):
        session_server_base()


def test_a_base_whose_client_is_the_pinned_one_is_accepted(session):
    base = freeze_session_base(session)

    assert base.client.commit == INFERENCEX_CLIENT_COMMIT
    assert frozen_base(session) == FrozenBase(session / BASE_LAUNCH_FILE, base)


def test_a_base_whose_client_is_off_the_pin_is_refused_naming_both_commits(session):
    drifted = "e" * 40
    freeze_base(session, dataclasses.replace(session_base(), client=ClientLaunch(tool="aiperf", commit=drifted)))

    with pytest.raises(BaseLaunchMismatch, match=f"{drifted}.*{INFERENCEX_CLIENT_COMMIT}.*new session"):
        frozen_base(session)


@pytest.mark.parametrize(
    ("conc", "launched_at"),
    [(4, 4), (2, 4), (8, 16), (16, 16), (64, 16)],
)
def test_a_point_is_seeded_at_its_concurrency_else_the_nearest_higher_else_the_highest(conc: int, launched_at: int):
    base = session_base(args=("--cap", "4"))
    launches = tuple(SourcePointLaunch(c, ("--cap", str(c)), {}) for c in (4, 16))
    base = dataclasses.replace(
        base, point=dataclasses.replace(base.point, source_concs=(4, 16), source_launches=launches)
    )

    assert server_base_at(base, conc).args == f"--cap {launched_at}"


def test_a_point_seeded_at_another_concurrency_holds_the_pinned_flags_as_the_base_launch_has_them():
    own = ("--mem-fraction-static", "0.8")
    at_16 = ("--mem-fraction-static=0.7", "--cuda-graph-max-bs", "16", "--chunked-prefill-size", "4096")
    launches = (SourcePointLaunch(4, own, {}), SourcePointLaunch(16, at_16, {}))
    base = session_base(args=own)
    base = dataclasses.replace(
        base, point=dataclasses.replace(base.point, source_concs=(4, 16), source_launches=launches)
    )
    pins = ServerPins(own, ("--cuda-graph-max-bs",))

    assert server_base_at(base, 16, pins).args == "--chunked-prefill-size 4096 --mem-fraction-static 0.8"
    assert server_base_at(base, 4, pins).args == "--mem-fraction-static 0.8"
    assert server_base_at(base, 16).args == " ".join(at_16)


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


@pytest.fixture
def shared_session(tmp_path: Path) -> Path:
    """A session directory on shared storage, ``2775``."""
    tmp_path.chmod(0o2775)
    directory = tmp_path / "session"
    directory.mkdir()
    directory.chmod(0o2775)
    return directory


def test_the_base_a_session_freezes_and_its_digest_are_the_groups_to_read(shared_session: Path) -> None:
    freeze_base(shared_session, session_base())

    assert _mode(shared_session / BASE_LAUNCH_FILE) == _mode(shared_session / BASE_LAUNCH_DIGEST_FILE) == 0o664


def test_a_base_launch_that_holds_a_credential_stays_owner_only(shared_session: Path) -> None:
    freeze_base(shared_session, session_base(args=("--api-key", "hf_" + "a" * 34)))

    assert _mode(shared_session / BASE_LAUNCH_FILE) == 0o600
