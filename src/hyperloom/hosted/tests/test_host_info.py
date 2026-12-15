# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import copy
import dataclasses
import json
import os
import subprocess
import sys
from datetime import datetime, timezone

import pytest

from hyperloom_common.child_env import without_credentials
from hyperloom_common.credential_names import is_credential_env_name
from hyperloom.hosted import host_info
from hyperloom.hosted.host_info import GrantRuntime, HostGroup, HostInfoError, Var, read_host_info, take_host_info
from hyperloom.sandbox import socket

#: Every host-only input whose value is a credential.
SECRET_VARS = tuple(name for name in host_info.HOST_ONLY_VARS if is_credential_env_name(name))
# Distinct, recognisable values, so a leak anywhere is found by a plain substring search.
_SECRETS = {name: f"sentinel-secret-{index}-{index}{index}{index}" for index, name in enumerate(SECRET_VARS)}
_ALL_GROUPS = tuple(HostGroup)


@pytest.fixture
def env(tmp_path):
    (tmp_path / "state").mkdir()
    (tmp_path / "campaign.json").write_text("{}")
    return {
        Var.INPUT_FILE: str(tmp_path / "campaign.json"),
        Var.RUN_ID: "run-1",
        Var.RUN_CREATED_AT: "2026-10-01T12:30:00Z",
        Var.STATE_DIR: str(tmp_path / "state"),
        Var.MCP_HOST: "0.0.0.0",
        Var.MCP_PORT: "8765",
        Var.SANDBOX_TEMPLATES: json.dumps({"measurement": {"1": "r1", "8": "r8"}, "dev": "d"}),
        Var.E2B_API_URL: "https://api.sandbox.example.test",
        Var.E2B_SANDBOX_URL: "https://sbx.example.test",
        Var.ARCHIVE_ENDPOINT_URL: "https://s3.example.test",
        Var.ARCHIVE_REGION: "us-east-1",
        Var.SOURCE_REPO: "AMD-AGI/Hyperloom",
        Var.SOURCE_SHA: "0123456789abcdef0123456789abcdef01234567",
        Var.GRANT_LIMITS: json.dumps({"max_sandboxes": 2, "max_gpus": 8, "gpu_hours": 4, "max_runtime_sec": 3600}),
        Var.NODE_NAME: "node-3",
        Var.CLAW_SESSION_ID: "sess-9",
        **_SECRETS,
    }


def test_a_complete_environment_reads_into_typed_fields(env, tmp_path):
    info = read_host_info(env, require=_ALL_GROUPS)

    assert info.input_file == tmp_path / "campaign.json"
    assert info.run_id == "run-1"
    assert info.run_created_at == datetime(2026, 10, 1, 12, 30, tzinfo=timezone.utc)
    assert info.sandbox_templates == {"measurement": {"1": "r1", "8": "r8"}, "dev": "d"}
    assert info.sandbox_keys.dev.reveal() == _SECRETS[Var.SANDBOX_KEY_DEV]
    assert (info.source_repo, info.source_sha) == ("AMD-AGI/Hyperloom", "0123456789abcdef0123456789abcdef01234567")


def test_the_retired_events_and_mcp_inputs_are_not_read_but_still_taken_from_the_environment(env):
    env[Var.EVENTS_DIR] = "relative/events"
    env[Var.MCP_PORT] = "not a port"
    env[Var.MCP_TOKEN] = "short"
    retired = (Var.EVENTS_DIR, Var.MCP_HOST, Var.MCP_PORT, Var.MCP_TOKEN)

    info = take_host_info(env, require=_ALL_GROUPS)

    assert info.run_id == "run-1"
    assert not [name for name in retired if name in env]
    assert set(retired) <= set(host_info.HOST_ONLY_VARS)


def test_every_missing_required_input_is_named_in_one_error():
    with pytest.raises(HostInfoError) as raised:
        read_host_info({}, require=_ALL_GROUPS)

    expected = set(host_info._RUN_INPUTS)
    for group in _ALL_GROUPS:
        expected.update(host_info._GROUP_VARS[group])
    assert set(raised.value.missing) == expected
    assert all(name in str(raised.value) for name in expected)


def test_a_blank_value_counts_as_missing(env):
    env[Var.RUN_ID] = "   "

    with pytest.raises(HostInfoError) as raised:
        read_host_info(env)

    assert raised.value.missing == (Var.RUN_ID,)


def test_the_profile_decides_what_is_required(env):
    for name in host_info._GROUP_VARS[HostGroup.SANDBOX]:
        del env[name]

    read_host_info(env)  # default: run, state, input

    with pytest.raises(HostInfoError) as raised:
        read_host_info(env, require=(HostGroup.SANDBOX,))
    assert set(raised.value.missing) == set(host_info._GROUP_VARS[HostGroup.SANDBOX])


def test_a_role_key_is_required_only_for_a_hosted_role(env):
    del env[Var.SANDBOX_KEY_MEASUREMENT]

    assert read_host_info(env).sandbox_keys.measurement is None
    with pytest.raises(HostInfoError) as raised:
        read_host_info(env, require=(HostGroup.MEASUREMENT_KEY,))
    assert raised.value.missing == (Var.SANDBOX_KEY_MEASUREMENT,)


def test_missing_and_malformed_inputs_are_reported_together(env):
    del env[Var.RUN_ID]
    env[Var.RUN_CREATED_AT] = "yesterday"

    with pytest.raises(HostInfoError) as raised:
        read_host_info(env)

    assert raised.value.missing == (Var.RUN_ID,)
    assert set(raised.value.invalid) == {Var.RUN_CREATED_AT}


@pytest.mark.parametrize(
    ("name", "value", "reason"),
    [
        (Var.SANDBOX_TEMPLATES, "{not json", "is not valid JSON"),
        (Var.SANDBOX_TEMPLATES, "[]", "must be a non-empty JSON object"),
        (Var.SANDBOX_TEMPLATES, "{}", "must be a non-empty JSON object"),
        (Var.SANDBOX_TEMPLATES, '{"measurement": 8}', "every entry must be a template name"),
        (Var.SANDBOX_TEMPLATES, '{"measurement": {"1": ""}}', "every entry must be a template name"),
        (Var.RUN_CREATED_AT, "yesterday", "ISO 8601"),
        (Var.RUN_CREATED_AT, "2026-10-01T12:30:00", "UTC offset"),
        (Var.E2B_API_URL, "ftp://x", "http or https URL"),
        (Var.E2B_API_URL, "https://user:pw@api.example.test", "must not carry credentials"),
        (Var.E2B_API_URL, "https://api.example.test/?token=abc", "must not carry credentials"),
        (Var.E2B_SANDBOX_URL, "https://sbx.example.test/#frag", "must not carry credentials"),
        (Var.E2B_SANDBOX_URL, "https://host:notaport", "not a valid URL"),
        (Var.INPUT_FILE, "relative.json", "absolute path"),
        (Var.INPUT_FILE, "/nonexistent/campaign.json", "not an existing file"),
        (Var.STATE_DIR, "/nonexistent/state", "not an existing directory"),
        (Var.SANDBOX_KEY_DEV, "two words", "whitespace or control"),
        (Var.SOURCE_SHA, "0123abc", "40-hex"),
        (Var.SOURCE_SHA, "0123456789ABCDEF0123456789abcdef01234567", "40-hex"),
        (Var.SOURCE_REPO, "two words", "whitespace or control"),
    ],
)
def test_a_malformed_input_is_refused_with_its_reason(env, name, value, reason):
    env[name] = value

    with pytest.raises(HostInfoError) as raised:
        read_host_info(env, require=_ALL_GROUPS)

    assert set(raised.value.invalid) == {name}
    assert reason in raised.value.invalid[name]
    assert name in str(raised.value)


def test_an_unrequired_input_that_is_set_is_still_checked(env):
    env[Var.E2B_API_URL] = "not a url"

    with pytest.raises(HostInfoError):
        read_host_info(env)


def test_reading_does_not_modify_the_environment(env):
    before = dict(env)

    read_host_info(env, require=_ALL_GROUPS)

    assert env == before


def test_take_removes_every_host_only_input_and_keeps_the_ones_others_read(env):
    env["USER_DATA_PATH"] = "/data"
    info = take_host_info(env, require=_ALL_GROUPS)

    assert not set(host_info.HOST_ONLY_VARS) & set(env)
    assert {name: env[name] for name in env} == {
        "NODE_NAME": "node-3",
        "CLAW_SESSION_ID": "sess-9",
        "USER_DATA_PATH": "/data",
    }
    assert info.sandbox_keys.dev.reveal() == _SECRETS[Var.SANDBOX_KEY_DEV]
    assert info.run_id == "run-1"


def test_take_leaves_the_environment_alone_when_the_read_fails(env):
    del env[Var.RUN_ID]
    before = dict(env)

    with pytest.raises(HostInfoError):
        take_host_info(env)

    assert env == before


# -- a grant handed to a run no host started --------------------------------------------------------------------
_HANDED_GRANT = (HostGroup.SANDBOX, HostGroup.MEASUREMENT_KEY, HostGroup.GRANT, HostGroup.SOURCE)
_RUN_ONLY = (Var.INPUT_FILE, Var.RUN_ID, Var.STATE_DIR)


def test_a_run_no_host_started_reads_its_grant_without_the_run_state_or_input(env):
    for name in _RUN_ONLY:
        del env[name]

    info = take_host_info(env, require=_HANDED_GRANT, require_run=False)

    assert (info.run_id, info.input_file, info.state_dir) == (None, None, None)
    assert info.run_created_at == datetime(2026, 10, 1, 12, 30, tzinfo=timezone.utc)
    assert info.grant_limits.max_gpus == 8
    assert info.sandbox_keys.measurement.reveal() == _SECRETS[Var.SANDBOX_KEY_MEASUREMENT]
    assert not [name for name in SECRET_VARS if name in env], "no child inherits a key"


def test_a_grant_missing_its_limits_start_or_source_names_each_and_no_value(env):
    for name in (*_RUN_ONLY, Var.GRANT_LIMITS, Var.RUN_CREATED_AT, Var.SOURCE_SHA, Var.SANDBOX_TEMPLATES):
        del env[name]

    with pytest.raises(HostInfoError) as raised:
        read_host_info(env, require=_HANDED_GRANT, require_run=False)

    expected = {Var.GRANT_LIMITS, Var.RUN_CREATED_AT, Var.SOURCE_SHA, Var.SANDBOX_TEMPLATES}
    assert set(raised.value.missing) == expected
    assert not [value for value in _SECRETS.values() if value in str(raised.value)]


# ---- secrets never print -------------------------------------------------------------------------------------


def _surfaces(info):
    return {
        "repr": repr(info),
        "str": str(info),
        "fstring": f"{info!r} {info} {info.sandbox_keys.dev} {info.sandbox_keys}",
        "asdict": repr(dataclasses.asdict(info)),
        "deepcopy": repr(copy.deepcopy(info)),
        "secret_format": format(info.sandbox_keys.dev, ">40"),
    }


@pytest.mark.parametrize("surface", ["repr", "str", "fstring", "asdict", "deepcopy", "secret_format"])
def test_no_secret_value_appears_in_any_rendering_of_the_host_info(env, surface):
    text = _surfaces(read_host_info(env, require=_ALL_GROUPS))[surface]

    assert not [value for value in _SECRETS.values() if value in text]


def test_no_secret_value_appears_in_an_error_message(env):
    del env[Var.RUN_ID]
    env[Var.E2B_API_URL] = "https://user:" + _SECRETS[Var.SANDBOX_KEY_DEV] + "@api.example.test"
    env[Var.RUN_CREATED_AT] = _SECRETS[Var.AWS_ACCESS_KEY_ID]
    env[Var.SANDBOX_TEMPLATES] = json.dumps({_SECRETS[Var.SANDBOX_KEY_SUBRUN]: 8})
    env[Var.E2B_SANDBOX_URL] = "https://sbx.example.test/?token=" + _SECRETS[Var.AWS_SESSION_TOKEN]

    with pytest.raises(HostInfoError) as raised:
        read_host_info(env, require=_ALL_GROUPS)

    text = f"{raised.value} {raised.value!r} {raised.value.invalid}"
    assert not [value for value in _SECRETS.values() if value in text]


def test_a_secret_cannot_be_pickled(env):
    import pickle

    with pytest.raises(TypeError):
        pickle.dumps(read_host_info(env).sandbox_keys.dev)


# ---- child processes never inherit them -----------------------------------------------------------------------


@pytest.mark.parametrize("name", SECRET_VARS)
def test_a_child_environment_built_without_credentials_lacks_each_credential(name):
    assert without_credentials({name: "credential", "PATH": "/bin"}) == {"PATH": "/bin"}


def test_a_child_started_without_env_sees_none_of_the_removed_inputs_and_still_sees_the_kept_ones(env, monkeypatch):
    for name, value in {**env, "USER_DATA_PATH": "/data"}.items():
        monkeypatch.setenv(name, value)

    take_host_info(os.environ, require=_ALL_GROUPS)
    out = subprocess.run(
        [sys.executable, "-c", "import os, json; print(json.dumps(sorted(os.environ)))"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout

    seen = set(json.loads(out))
    assert not [name for name in host_info.HOST_ONLY_VARS if name in seen]
    assert {"NODE_NAME", "CLAW_SESSION_ID", "USER_DATA_PATH"} <= seen


# -- the granted totals ------------------------------------------------------------------------------------------
_GRANT = {"max_sandboxes": 9, "max_gpus": 16, "gpu_hours": 12.5, "max_runtime_sec": 36000}


def test_the_grant_limits_are_optional_and_read_when_set(env):
    del env[Var.GRANT_LIMITS]
    assert read_host_info(env).grant_limits is None

    env[Var.GRANT_LIMITS] = json.dumps(_GRANT)
    assert dataclasses.asdict(read_host_info(env).grant_limits) == _GRANT


def test_an_unknown_key_of_the_grant_is_ignored(env):
    env[Var.GRANT_LIMITS] = json.dumps({**_GRANT, "roles": {"dev": 1}})
    assert dataclasses.asdict(read_host_info(env).grant_limits) == _GRANT


def test_a_grant_that_states_only_its_runtime_is_read_as_a_runtime_grant(env):
    env[Var.GRANT_LIMITS] = json.dumps({"max_runtime_sec": 7200})
    info = read_host_info(env)
    assert info.grant_limits == GrantRuntime(7200)
    with pytest.raises(ValueError, match="states only max_runtime_sec"):
        info.sandbox_grant()


def test_a_grant_that_states_some_of_its_totals_is_refused_naming_the_others(env):
    env[Var.GRANT_LIMITS] = json.dumps({"max_sandboxes": 2, "max_gpus": 8})
    with pytest.raises(HostInfoError) as raised:
        read_host_info(env)
    assert "states no max_runtime_sec, gpu_hours" in raised.value.invalid[Var.GRANT_LIMITS]


@pytest.mark.parametrize(
    ("value", "reason"),
    [
        ("not json", "is not valid JSON"),
        ("[1, 2]", "must be a JSON object"),
        (json.dumps({**_GRANT, "max_gpus": -1}), "max_gpus must be a number >= 0"),
        (json.dumps({**_GRANT, "gpu_hours": "12"}), "gpu_hours must be a number >= 0"),
        (json.dumps({**_GRANT, "max_sandboxes": True}), "max_sandboxes must be a number >= 0"),
        (json.dumps({**_GRANT, "max_runtime_sec": 1.5}), "max_runtime_sec must be a whole number"),
        (json.dumps({**_GRANT, "max_gpus": 0}), "a grant has at least one sandbox, one GPU"),
    ],
)
def test_malformed_grant_limits_are_refused_with_the_reason(env, value, reason):
    env[Var.GRANT_LIMITS] = value
    with pytest.raises(HostInfoError) as raised:
        read_host_info(env)
    assert reason in raised.value.invalid[Var.GRANT_LIMITS]


def test_take_removes_the_grant_limits_from_the_environment(env):
    env[Var.GRANT_LIMITS] = json.dumps(_GRANT)
    info = take_host_info(env)
    assert Var.GRANT_LIMITS not in env and Var.GRANT_LIMITS in host_info.HOST_ONLY_VARS
    assert info.grant_limits.gpu_hours == 12.5


# -- metadata added to every sandbox create ----------------------------------------------------------------------
_WORKSPACE = "sentinel-metadata-value-77"


def test_the_sandbox_metadata_is_optional_and_read_when_set(env):
    assert read_host_info(env).sandbox_metadata == {}, "unset"
    for blank in ("", "  "):
        env[Var.SANDBOX_METADATA] = blank
        assert read_host_info(env, require=_ALL_GROUPS).sandbox_metadata == {}, "blank counts as unset"
    env[Var.SANDBOX_METADATA] = "{}"
    assert read_host_info(env).sandbox_metadata == {}
    env[Var.SANDBOX_METADATA] = json.dumps({"agent-sandbox.io/workspace": _WORKSPACE, "team.example/x": "y z"})
    assert read_host_info(env).sandbox_metadata == {"agent-sandbox.io/workspace": _WORKSPACE, "team.example/x": "y z"}


_LONG_ENTRIES = {f"k{index}": "v" for index in range(17)}


@pytest.mark.parametrize(
    ("value", "reason"),
    [
        ("{not json", "is not valid JSON"),
        ('["a"]', "must be a JSON object"),
        ('"text"', "must be a JSON object"),
        (json.dumps({"k": 1}), "the value of key 'k' must be a string"),
        (json.dumps({"k": None}), "the value of key 'k' must be a string"),
        (json.dumps({"k": {"nested": "v"}}), "the value of key 'k' must be a string"),
        (json.dumps({"k": ""}), "the value of key 'k' must be 1 to 1024 characters"),
        (json.dumps({"k": "v" * 1025}), "the value of key 'k' must be 1 to 1024 characters"),
        (json.dumps({"k": "line\nbreak"}), "the value of key 'k' contains a control character"),
        (json.dumps({"": "v"}), "every key must be a non-empty string"),
        (json.dumps({"a key": "v"}), "a key contains whitespace or a control character"),
        (json.dumps({"k" * 257: "v"}), "a key is longer than 256 characters"),
        ('{"k": "v1", "k": "v2"}', "key 'k' appears more than once"),
        (json.dumps(_LONG_ENTRIES), "must have at most 16 entries"),
        (
            json.dumps({"k": "v" * 1000, "l": "v" * 1000, "m": "v" * 1000, "n": "v" * 1000, "o": "v" * 100}),
            "4096 bytes",
        ),
    ],
)
def test_malformed_sandbox_metadata_is_refused_with_the_reason_and_never_the_value(env, value, reason):
    env[Var.SANDBOX_METADATA] = value
    with pytest.raises(HostInfoError) as raised:
        read_host_info(env)
    assert set(raised.value.invalid) == {Var.SANDBOX_METADATA}
    assert reason in raised.value.invalid[Var.SANDBOX_METADATA]
    assert Var.SANDBOX_METADATA in str(raised.value)
    assert "v1" not in str(raised.value) and "vvvv" not in str(raised.value) and "break" not in str(raised.value)


def test_limits_hold_at_their_edges(env):
    """16 entries, a 256-character key and a 1024-character value are within the limits."""
    fits = {f"k{index}": "v" for index in range(15)} | {"k" * 256: "v" * 1024}
    env[Var.SANDBOX_METADATA] = json.dumps(fits)
    assert read_host_info(env).sandbox_metadata == fits


#: Spelled out, not read from the module: a key dropped from the reserved set must fail here.
_RESERVED = [
    *(
        f"agent-sandbox.io/{name}"
        for name in (
            "idempotency-key",
            "pending-timeout",
            "priority",
            "avoid-nodes",
            "async",
            "node-name",
            "signing-public-key",
            "same-node",
            "preferred-node",
            "nodes",
            "owner-user-id",
            "cluster-kind",
            "ssh-key-sealed",
        )
    ),
    "hyperloom.run-id",
    "hyperloom.anything-later",
]


@pytest.mark.parametrize("key", _RESERVED)
def test_a_key_hyperloom_writes_is_refused_naming_the_key_and_not_the_value(env, key):
    env[Var.SANDBOX_METADATA] = json.dumps({"agent-sandbox.io/workspace": "w", key: _WORKSPACE})
    with pytest.raises(HostInfoError) as raised:
        read_host_info(env)
    why = raised.value.invalid[Var.SANDBOX_METADATA]
    assert repr(key) in why and "by Hyperloom" in why
    assert _WORKSPACE not in str(raised.value)


def test_bad_sandbox_metadata_is_reported_with_the_other_bad_inputs(env):
    del env[Var.RUN_ID]
    env[Var.RUN_CREATED_AT] = "yesterday"
    env[Var.SANDBOX_METADATA] = json.dumps({socket.PENDING_TIMEOUT_KEY: "60"})
    with pytest.raises(HostInfoError) as raised:
        read_host_info(env)
    assert raised.value.missing == (Var.RUN_ID,)
    assert set(raised.value.invalid) == {Var.RUN_CREATED_AT, Var.SANDBOX_METADATA}


def test_take_removes_the_sandbox_metadata_from_the_environment(env):
    env[Var.SANDBOX_METADATA] = json.dumps({"agent-sandbox.io/workspace": _WORKSPACE})
    info = take_host_info(env)
    assert Var.SANDBOX_METADATA not in env and Var.SANDBOX_METADATA in host_info.HOST_ONLY_VARS
    assert info.sandbox_metadata == {"agent-sandbox.io/workspace": _WORKSPACE}
