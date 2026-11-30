# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Replay sufficiency: the seven carried-over gaps and their fail-closed codes (R1b)."""

from __future__ import annotations

import json

import pytest

from hyperloom.orchestrator.enablement.recipe.build_inputs import ambient_closure, build_input_record
from hyperloom.orchestrator.enablement.recipe.credentials import (
    classify_credential_class,
    classify_credential_value,
    detect_credential_channels,
    sanitize_command_text,
    url_userinfo,
)
from hyperloom.common.url_userinfo import strip_url_userinfo
from hyperloom.orchestrator.enablement.recipe.setup_ledger import SetupExecution, build_execution_row, command_digest
from hyperloom.orchestrator.enablement.runtime import targeted_build
from hyperloom.orchestrator.enablement.runtime.build_actions import TargetedBuildAction
from hyperloom.orchestrator.state.shared_state import EnablementRound

NO_FS = "/nonexistent-probe-root"


def _row(cmd="pip install foo", *, seq=1, outcome="applied", task="r1", env=None):
    return build_execution_row(
        SetupExecution(seq=seq, round_task_id=task, cmd_index=0, cmd=cmd, source="proposed", outcome=outcome),
        env=env,
        fs_root=NO_FS,
    )


def _marked(rows, *, round_task_id, disposition, accepted):
    rnd = EnablementRound(setup_executions=list(rows))
    rnd.mark_setup_round(round_task_id, disposition, accepted=accepted)
    return rnd.setup_executions


def _accepted(rows, task="r1"):
    return _marked(rows, round_task_id=task, disposition="kept", accepted=True)


def test_an_outcome_outside_the_recorded_vocabulary_is_refused():
    """The ledger's rules read the outcome, so an unknown one is a silent gap."""
    with pytest.raises(ValueError):
        _row(outcome="partially_applied")


def test_a_later_keep_takes_presence_from_the_earlier_one():
    """Only one round terminates the lane, so only its rows may claim presence."""
    cmd = "pip install foo"
    first = _accepted([_row(cmd, seq=1, task="t1")], task="t1")
    assert first[0]["present_at_final_launch"] is True

    second = _marked(
        [*first, _row("pip install bar", seq=2, task="t2")],
        round_task_id="t2",
        disposition="kept",
        accepted=True,
    )
    by_seq = {row["seq"]: row for row in second}
    assert by_seq[1]["present_at_final_launch"] is False
    assert by_seq[2]["present_at_final_launch"] is True


@pytest.mark.parametrize(
    "cmd",
    [
        "pip install --index-url https://user:token@host/simple pkg",
        "pip install --index-url=https://user:token@host/simple pkg",
        "pip install --index-url 'https://user:token@host/simple' pkg",
    ],
)
def test_credentialed_command_is_sanitized_without_losing_its_digest(cmd):
    """Sanitization is of the recorded text only: the digest that counts
    occurrences is over the verbatim string, so the three spellings the
    allowlist admits equally still collapse onto one command."""
    rows = [_row(cmd, seq=i, outcome=outcome) for i, outcome in enumerate(("applied", "failed"), start=1)]
    for row in rows:
        assert "user:token" not in row["cmd_sanitized"] and "host" not in row["cmd_sanitized"]
        assert row["cmd_digest"] == command_digest(cmd)
    assert len({row["cmd_digest"] for row in rows}) == 1
    assert {row["credential_class"] for row in rows} == {"index_url"}


@pytest.mark.parametrize(
    ("component", "default_prefix", "default_jobs"),
    [("aiter", "_AITER", 3), ("framework_ext", "_AITER", 3), ("sgl_kernel", "_SGLANG", 5), ("vllm_source", "_VLLM", 7)],
)
@pytest.mark.parametrize("repo_url", ["", "   ", "https://example.com/override"])
def test_build_inputs_follow_driver_defaults(monkeypatch, component, default_prefix, default_jobs, repo_url):
    default_repo = f"https://example.com/{component}"
    monkeypatch.setattr(targeted_build, f"{default_prefix}_DEFAULT_REPO", default_repo)
    monkeypatch.setattr(targeted_build, f"{default_prefix}_DEFAULT_MAX_JOBS", default_jobs)
    action = TargetedBuildAction(
        gap_id="gap",
        framework="vllm",
        component=component,
        capability="build",
        repo_url=repo_url,
    )

    record = build_input_record(action, installed_versions={}, ambient_env={}, fs_root=NO_FS)

    assert record["repo_url"] == (repo_url.strip() or default_repo)
    assert record["max_jobs"] == default_jobs


def test_ambient_closure_tracks_build_effective_names_and_ignores_presentation():
    base = {"PATH": "/usr/bin", "ROCM_PATH": "/opt/rocm", "PIP_INDEX_URL": "https://a", "TERM": "xterm"}
    for changed in ("PATH", "ROCM_PATH", "PIP_INDEX_URL"):
        other = {**base, changed: "different"}
        assert ambient_closure(other, component="aiter") != ambient_closure(base, component="aiter")
    assert ambient_closure({**base, "TERM": "dumb"}, component="aiter") == ambient_closure(base, component="aiter")


def test_driver_overwritten_names_are_per_driver():
    env = {"PYTORCH_ROCM_ARCH": "gfx942", "HOME": "/root"}
    assert "PYTORCH_ROCM_ARCH" not in ambient_closure(env, component="aiter")
    assert "PYTORCH_ROCM_ARCH" in ambient_closure(env, component="sgl_kernel")
    assert "HOME" in ambient_closure(env, component="aiter")


@pytest.mark.parametrize("component", ["vllm_source", "framework_ext"])
def test_driver_overwritten_names_follow_the_dispatched_driver(component):
    """framework_ext runs the AITER driver and vllm_source the vLLM driver; both overwrite these."""
    env = {"PYTORCH_ROCM_ARCH": "gfx942", "MAX_JOBS": "64", "HOME": "/root"}
    closure = ambient_closure(env, component=component)
    assert "PYTORCH_ROCM_ARCH" not in closure
    assert "MAX_JOBS" not in closure
    assert "HOME" in closure


def test_a_build_spawned_with_a_credentialed_index_env_classifies_it():
    """The build inherits the whole environment, so the channel is its input too."""

    class _Action:
        component = "aiter"
        repo_url = "https://github.com/ROCm/aiter"
        ref = "v1"
        gpu_arch = "gfx950"

    record = build_input_record(
        _Action(),
        installed_versions={"aiter_ref": "v1", "sha": "s"},
        ambient_env={"PIP_INDEX_URL": "https://user:token@h/simple", "PATH": "/b", "HOME": "/h"},
        fs_root=NO_FS,
    )
    assert record["credential_channels"] == ["pip_index_env"]
    assert "token" not in json.dumps(record)


@pytest.mark.parametrize("host", ["github.com", "host]", "[host"])
def test_credentialed_repo_url_is_stripped_and_classified(host):
    class _Action:
        component = "aiter"
        repo_url = f"https://user:token@{host}/org/repo"
        ref = "v1"
        gpu_arch = "gfx950"

    record = build_input_record(_Action(), installed_versions={}, ambient_env={}, fs_root=NO_FS)
    assert record["repo_url"] == f"https://{host}/org/repo"
    # A repository URL is under no index option, so it takes the closed
    # vocabulary's catch-all rather than borrowing a flag's class.
    assert record["credential_class"] == "opaque_credential"


def test_credential_classes_over_the_admitted_grammar():
    assert classify_credential_class("pip install --index-url https://user:token@host/simple foo") == "index_url"
    assert classify_credential_class("pip install git+https://user:token@host/repo@main") == "vcs_url"
    assert classify_credential_class("pip install --find-links https://u:t@h/links foo") == "find_links"
    assert classify_credential_class("conda install -c https://u:t@h/chan foo") == "channel"
    assert classify_credential_class("npm install --registry https://u:t@h/ foo") == "registry"
    # An auth token is not a URL, so the option alone is what names the class.
    assert classify_credential_class("npm install --_authToken t0ken foo") == "registry"
    assert classify_credential_class("apt-get install -y https://u:t@h/foo.deb") == "apt_source"
    assert classify_credential_class("pip install foo") is None


@pytest.mark.parametrize(
    ("command", "credential_class"),
    [
        ("pip install -ihttps://user:token@host/simple foo", "index_url"),
        ("pip install -fhttps://user:token@host/links foo", "find_links"),
        ("conda install -chttps://user:token@host/channel foo", "channel"),
        ("pip install -ihttps://user:token@host/simple?k=v foo", "index_url"),
        ("conda install -chttps://user:token@host/channel?k=v foo", "channel"),
    ],
)
def test_compact_short_options_are_classified_and_sanitized(command, credential_class):
    row = _row(command)
    assert row["credential_class"] == credential_class
    assert "user:token" not in row["cmd_sanitized"]
    assert "host" not in row["cmd_sanitized"]


@pytest.mark.parametrize(
    ("command", "sanitized"),
    [
        ("rm -rf /tmp/x", "rm -rf /tmp/x"),
        (
            "pip install -rrequirements.txt -c constraints.txt foo",
            "pip install -rrequirements.txt -c constraints.txt foo",
        ),
        ("pip install -ihttps://user:token@host/simple foo", "pip install -i<index_url> foo"),
        ("pip install -ihttps://user:token@host/simple?k=v foo", "pip install -i<index_url> foo"),
        ("pip install -i=https://user:token@host/simple?k=v foo", "pip install -i=<index_url> foo"),
        ("pip install --index-url=https://user:token@host/simple foo", "pip install --index-url=<index_url> foo"),
        ("pip install --index-url https://user:token@host/simple foo", "pip install --index-url <index_url> foo"),
    ],
)
def test_sanitizing_keeps_each_option_as_written(command, sanitized):
    assert sanitize_command_text(command) == sanitized


def test_a_secret_shaped_assignment_keeps_its_own_class():
    assert classify_credential_class("HF_TOKEN=abc pip install foo") == "env_assignment"
    assert "abc" not in _row("HF_TOKEN=abc pip install foo")["cmd_sanitized"]


def test_an_unparseable_command_still_redacts_a_credentialed_url():
    sanitized = sanitize_command_text('pip install --index-url https://user:token@private.example/simple "unclosed')
    assert "user" not in sanitized
    assert "token" not in sanitized
    assert "private.example" not in sanitized
    assert "/simple" not in sanitized


@pytest.mark.parametrize(
    ("url", "userinfo", "stripped"),
    [
        ("https://user:token@host]/simple", "user:token", "https://host]/simple"),
        ("https://user:token@[host/simple", "user:token", "https://[host/simple"),
        ("https://user:token@[::1/simple", "user:token", "https://[::1/simple"),
        ("git+https://user:token@host]/repo@main", "user:token", "git+https://host]/repo@main"),
        ("https://user:tok@en@host]/simple?q=a@b#c@d", "user:tok@en", "https://host]/simple?q=a@b#c@d"),
    ],
)
def test_malformed_url_userinfo_is_detected_and_stripped(url, userinfo, stripped):
    assert url_userinfo(url) == userinfo
    assert strip_url_userinfo(url) == stripped
    assert classify_credential_value(url) is not None


@pytest.mark.parametrize(
    ("url", "stripped"),
    [
        ("pkg@https://user:tok@host/x.whl", "pkg@https://host/x.whl"),
        ("mypkg @ https://user:tok@host/x.whl", "mypkg @ https://host/x.whl"),
    ],
)
def test_direct_reference_url_userinfo_is_detected_and_stripped(url, stripped):
    assert url_userinfo(url) == "user:tok"
    assert strip_url_userinfo(url) == stripped
    assert classify_credential_value(url) == "opaque_credential"


def test_a_bare_credentialed_url_is_not_borrowed_from_the_index_flag():
    assert classify_credential_value("https://u:t@h/r") == "opaque_credential"
    assert classify_credential_value("git+https://u:t@h/r") == "vcs_url"
    assert classify_credential_value("https://u:t@h/simple", option="--index-url") == "index_url"
    assert classify_credential_value("https://h/r") is None


def test_credential_class_records_no_userinfo_host_or_operand():
    found = classify_credential_class("pip install --index-url https://user:token@host/simple foo")
    assert "token" not in found and "host" not in found


def test_clone_channels_are_classified_on_the_acquisition_path():
    assert detect_credential_channels({"SSH_AUTH_SOCK": "/tmp/sock"}, fs_root=NO_FS) == ["ssh_agent"]
    assert detect_credential_channels({"GIT_SSH_COMMAND": "ssh -i k"}, fs_root=NO_FS) == ["git_ssh_command"]


def test_a_git_config_helper_alone_classifies_nothing():
    """No config is read, so a helper named only in git config is invisible."""
    assert detect_credential_channels({"HOME": NO_FS}, fs_root=NO_FS) == []


def _log(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return str(path)


def test_observed_model_binding_is_read_for_sglang_and_vllm(tmp_path):
    from hyperloom.common.launch_log_evidence import observed_model_binding_from_log, split_launch_flags

    sglang = _log(
        tmp_path,
        "sglang.log",
        "INFO python3 -m sglang.launch_server --model-path /models/a --tp-size 8 --mem-fraction-static 0.9\n",
    )
    vllm_serve = _log(tmp_path, "vllm_serve.log", "INFO vllm serve /models/b --tensor-parallel-size 4\n")
    vllm_module = _log(
        tmp_path,
        "vllm_module.log",
        "INFO python -m vllm.entrypoints.openai.api_server --model /models/c --tp 2\n",
    )
    for path, framework, tp in ((sglang, "sglang", "8"), (vllm_serve, "vllm", "4"), (vllm_module, "vllm", "2")):
        binding = observed_model_binding_from_log(path, framework)
        assert binding["model_digest"].startswith("sha256:")
        assert binding["tp"] == tp
        assert "/models/" not in str(binding)
    # The forwarded flags still carry no model or parallelism operand.
    forwarded = split_launch_flags("--model /models/b --tensor-parallel-size 4 --mem-fraction-static 0.9")
    assert forwarded == "--mem-fraction-static 0.9"


def test_framework_outside_the_marker_table_has_no_observable_binding(tmp_path):
    from hyperloom.common.launch_log_evidence import observed_model_binding_from_log

    atom = _log(tmp_path, "atom.log", "INFO atom_server --model-path /models/a\n")
    assert observed_model_binding_from_log(atom, "atom") == {}


def test_provision_result_carries_the_resolved_identity_fields():
    from hyperloom.orchestrator.enablement.runtime.stack_actions import ProvisionResult

    state = ProvisionResult(
        ok=True,
        resolved_ref="c" * 40,
        resolved_packages={"sglang": {"version": "0.4", "artifact_digest": "sha256:w"}},
    ).to_state()
    assert state["resolved_ref"] == "c" * 40
    assert state["resolved_packages"]["sglang"]["artifact_digest"] == "sha256:w"


def test_resolved_clone_ref_reads_the_commit_the_clone_landed_on():
    from hyperloom.orchestrator.enablement.runtime.adapters import _resolved_clone_ref

    class _Completed:
        returncode = 0
        stdout = "d" * 40 + "\n"

    assert _resolved_clone_ref("/checkout", run=lambda *_a, **_k: _Completed()) == "d" * 40


def test_resolved_packages_reports_version_and_record_digest():
    from hyperloom.orchestrator.enablement.runtime.adapters import _resolved_packages

    class _Completed:
        returncode = 0
        stdout = '{"sglang": {"version": "0.4", "artifact_digest": "sha256:w"}}'

    resolved = _resolved_packages("/py", ["sglang"], run=lambda *_a, **_k: _Completed())
    assert resolved == {"sglang": {"version": "0.4", "artifact_digest": "sha256:w"}}
    assert _resolved_packages("/py", [], run=lambda *_a, **_k: _Completed()) == {}


def test_a_round_with_no_task_id_claims_no_ledger_rows():
    """Rows a lane never identified stay unreported, never silently accepted."""
    rows = [_row("pip install x", seq=1, task="r1")]
    unchanged = _marked(rows, round_task_id="", disposition="kept", accepted=True)
    assert unchanged[0]["round_disposition"] == "unreported"
    assert unchanged[0]["present_at_final_launch"] is False


# --------------------------------------------------------------------------
# The multi-round fail-open: a recipe that replays more rounds than the session
# captured. The producing side is expected to capture the whole accepted stack;
# these pin the *deciding* side, so a producer that regresses to the final round
# alone is refused here rather than certified.
# --------------------------------------------------------------------------


# ---- The delivery contract over referenced payloads (B43) -------------------
#
# A recipe names bytes its manifests and digests stand for. Those bytes travel
# in the bundle's overlay, not in the section, so a recipe can read complete
# while what it points at was never shipped. These cover the one claim an
# independent consumer cannot check for itself.
