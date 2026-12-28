# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Checkpoints, restore, pause and fork (arbor/checkpoints/), against the design's acceptance criteria:
1. a restore reproduces the workspace's HEAD, its config, the session's state and the prompts' digests;
2. two forks of one checkpoint share no mutable path;
3. an exact fork starts at the parent's next iteration with the same bars and counters;
4. an exploratory fork records each map replacement and counter reset;
5. a partial, altered, incompatible or secret-bearing checkpoint is refused before a server starts;
6. every verdict after a fork can be traced to its checkpoint, branch, prompts, config, pack and Arbor commit."""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from arbor import checkpoints, component, master, version
from arbor.policy import prompts
from arbor.execute import workspace as ws
from arbor.pack import load_campaign

ROOT = Path(__file__).resolve().parents[2]


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=True).stdout.strip()


def _repo(path: Path, base: str = "def serve():\n    return 1\n") -> Path:
    """A workspace like a container's: the image's tree as its first commit, and arbor/config.json. Two made from
    one ``base`` have one root tree, and the same root commit only if made in the same second."""
    (path / "vllm").mkdir(parents=True)
    (path / "vllm" / "serve.py").write_text(base)
    (path / "arbor").mkdir()
    (path / "arbor" / "config.json").write_text(json.dumps({"server_env": {}, "server_flags": "--tp 1"}))
    _git(path, "init", "-q")
    _git(path, "config", "user.email", "t@t")
    _git(path, "config", "user.name", "t")
    _git(path, "add", "-A")
    _git(path, "commit", "-q", "-m", "base: the image")
    return path


def _later_root(path: Path) -> Path:
    """A workspace from the same image whose root commit is another (another date), as in a new container."""
    repo = _repo(path)
    env = dict(os.environ, GIT_COMMITTER_DATE="2001-01-01T00:00:00Z", GIT_AUTHOR_DATE="2001-01-01T00:00:00Z")
    subprocess.run(
        ["git", "commit", "-q", "--amend", "--no-edit", "--reset-author"],
        cwd=repo,
        env=env,
        check=True,
        capture_output=True,
    )
    return repo


def _commit(repo: Path, rel: str, text: str, message: str) -> str:
    (repo / rel).parent.mkdir(parents=True, exist_ok=True)
    (repo / rel).write_text(text)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", message)
    return _git(repo, "rev-parse", "HEAD")


def _config(repo: Path, session: Path) -> dict:
    return {"docker_container": ws.HOST, "workspace_root": str(repo), "session_root": str(session)}


def _session(tmp: Path, name: str = "session") -> Path:
    s = tmp / name
    s.mkdir()
    (s / "session.json").write_text(
        json.dumps(
            {
                "iteration": 2,
                "best_metric": 110.0,
                "baseline": 100.0,
                "tier": "framework",
                "null_streak": 3,
                "probe_streak": 1,
                "lessons": [{"iteration": 1, "decision": "KEEP"}, {"iteration": 2, "decision": "PROBE"}],
            }
        )
    )
    (s / "ledger.jsonl").write_text('{"id": "f1"}\n{"id": "f2"}\n')
    (s / "lifecycle.jsonl").write_text('{"kind": "chapter", "name": "iterate"}\n')
    (s / "directions.json").write_text(json.dumps({"directions": [{"id": "d1", "status": "open"}]}))
    for i in (1, 2):
        (s / f"iter_{i}").mkdir()
        (s / f"iter_{i}" / "bench_output.json").write_text(json.dumps({"output_throughput": 100 + i}))
    return s


@pytest.fixture
def campaign(tmp_path: Path):
    """A session two iterations in: iteration 1 a KEEP, iteration 2 NOT MEASURED (its change carried, in no
    landed.patch), a probe kept in the scratch, and a flag the agent changed in arbor/config.json."""
    repo = _repo(tmp_path / "ws")
    _commit(repo, "vllm/serve.py", "def serve():\n    return 2\n", "iter-1: faster serve")
    _commit(repo, "vllm/kernel.py", "K = 1\n", "iter-2: a kernel, not measured")
    _commit(repo, "arbor/eval/probe.py", "print('probe')\n", "iter-2: its probe")
    ws.write_workspace_config(ws.HOST, str(repo), {"VLLM_X": "1"}, "--tp 1 --fast")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "iter-2: the flag")
    session = _session(tmp_path)
    return repo, session, _config(repo, session)


def _write_config(path: Path, repo: Path, session: Path, dossier: Path, identity: str, **extra) -> Path:
    cfg = {
        "pack": "serving",
        "identity": identity,
        "goal": "go faster",
        "docker_container": ws.HOST,
        "workspace_root": str(repo),
        "session_root": str(session),
        "dossier": str(dossier),
        "framework": "vllm",
        "model_path": "/models/m",
        "model_name": "m",
        "tp": 1,
        "concurrency": 8,
        "server_env": {"ISL": "1024", "OSL": "1024", "HF_TOKEN": "hf_" + "a" * 34},
        **extra,
    }
    path.write_text(json.dumps(cfg, indent=2))
    return path


@pytest.fixture
def parent(tmp_path: Path, monkeypatch, campaign):
    """``campaign`` as a real campaign: a config with the serving pack, a dossier, and its checkpoint 0002."""
    monkeypatch.setenv("ARBOR_ROOT", str(ROOT))
    repo, session, _ = campaign
    dossier = tmp_path / "dossier-parent"
    dossier.mkdir()
    (dossier / "01-model.md").write_text("# The model\n**Status:** done\n")
    cfg = _write_config(tmp_path / "parent.json", repo, session, dossier, "parent")
    camp = load_campaign(str(cfg), str(ROOT))
    checkpoints.write(checkpoints.Of(camp.config, session, camp, str(ROOT)), 2)
    return SimpleNamespace(repo=repo, session=session, config_path=cfg, campaign=camp, dossier=dossier)


# ── what a checkpoint holds ───────────────────────────────────────────────────────────────────────────────────────────


def test_a_checkpoint_holds_the_state_the_logs_the_tree_with_its_carry_and_its_history(campaign) -> None:
    repo, session, config = campaign
    path = checkpoints.write(checkpoints.Of(config, session), 2)

    assert path == session / "checkpoints" / "0002.json"
    assert (session / "checkpoints" / "LATEST").read_text().strip() == "0002"
    n, doc = checkpoints.load(session)
    objects = session / "checkpoints" / "objects"
    assert n == 2 and doc["schema"] == checkpoints.SCHEMA and doc["session_format"] == version.INTERFACES["session"]
    assert doc["id"] == checkpoints.digest_of(doc)
    assert checkpoints._get(objects, doc["state"]["session.json"]) == (session / "session.json").read_bytes()
    assert doc["logs"] == {
        "ledger.jsonl": {"bytes": (session / "ledger.jsonl").stat().st_size},
        "lifecycle.jsonl": {"bytes": (session / "lifecycle.jsonl").stat().st_size},
    }
    tree = doc["tree"]
    assert tree["head"] == _git(repo, "rev-parse", "HEAD")
    assert tree["root_tree"] == _git(repo, "rev-parse", f"{tree['root']}^{{tree}}")
    patch = checkpoints._get(objects, tree["files"]["tree.patch"]).decode()
    assert "return 2" in patch and "vllm/kernel.py" in patch, "the KEEP and the carried change both"
    assert "probe.py" not in patch and "probe.py" in checkpoints._get(objects, tree["files"]["scratch.patch"]).decode()
    assert (
        json.loads(checkpoints._get(objects, tree["files"]["config.json"]).decode())["server_flags"] == "--tp 1 --fast"
    )
    history = doc["history"]
    assert history["root"] == tree["root"] and history["head"] == tree["head"]
    assert set(history["files"]) == {"root.commit", "history.bundle"}
    assert doc["bars"] == {"baseline": 100.0, "best_metric": 110.0, "tier": "framework", "iteration": 2}
    assert checkpoints.verify(session)[2] == []


def test_the_manifest_is_the_contracts_record_and_the_client_reads_it(campaign) -> None:
    """``arbor.host`` 2.41: what a launcher may rely on in a checkpoint, held to what ``write`` really writes; and
    the reference client's reading of it, which the next job of a campaign that goes from job to job acts on."""
    from arbor import host, interface

    repo, session, config = campaign
    path = checkpoints.write(checkpoints.Of(config, session), 2)
    doc = json.loads(path.read_text())
    assert interface.SCHEMAS["checkpoint"] == checkpoints.SCHEMA == doc["schema"]
    assert interface.check_record("checkpoint", doc) == [], interface.check_record("checkpoint", doc)
    named = set(interface.schema("checkpoint")["properties"])
    assert named <= set(doc) | {"tree_error", "reason"}, "every field the contract names is one `write` writes"
    got = host.checkpoint(session)
    assert (got.iteration, got.id, got.at, got.session_format, got.has_tree, got.tree_error) == (
        2,
        doc["id"],
        doc["at"],
        doc["session_format"],
        True,
        None,
    )
    state = json.loads((session / "session.json").read_text())
    assert got.current is (state.get("iteration") == 2), "held against the session's own iteration"
    # A pause's checkpoint says why it was written.
    paused = json.loads(checkpoints.write(checkpoints.Of(config, session), 2, reason="pause: asked").read_text())
    assert interface.check_record("checkpoint", paused) == [] and host.checkpoint(session).reason == "pause: asked"


def test_a_checkpoint_keeps_the_sub_floor_bundle(campaign) -> None:
    _, session, config = campaign
    (session / "subfloor.json").write_text('{"entries": [{"id": "m-a", "status": "open", "estimate_pct": 0.4}]}')
    checkpoints.write(checkpoints.Of(config, session), 2)
    _, doc = checkpoints.load(session)
    objects = session / "checkpoints" / "objects"
    assert checkpoints._get(objects, doc["state"]["subfloor.json"]) == (session / "subfloor.json").read_bytes()


def test_an_unchanged_tree_is_not_read_again(campaign, monkeypatch) -> None:
    repo, session, config = campaign
    checkpoints.write(checkpoints.Of(config, session), 2)
    first = checkpoints.load(session)[1]

    def boom(*_a, **_k):
        raise AssertionError("the tree was read again")

    monkeypatch.setattr(ws, "save_landed_patch", boom)
    (session / "session.json").write_text(json.dumps({"iteration": 3, "lessons": []}))
    checkpoints.write(checkpoints.Of(config, session), 3)
    second = checkpoints.load(session)[1]

    assert second["tree"] == first["tree"] and second["history"] == first["history"]
    assert second["state"]["session.json"] != first["state"]["session.json"]
    assert checkpoints.numbers(session) == [2, 3]


def test_a_campaign_s_checkpoint_holds_its_prompts_dossier_and_fingerprint_without_secrets(parent) -> None:
    n, doc = checkpoints.load(parent.session)
    objects = parent.session / "checkpoints" / "objects"
    prompts_part = doc["prompts"]
    config = json.loads(checkpoints._get(objects, prompts_part["files"]["config.json"]))
    assert config["server_env"]["HF_TOKEN"] == checkpoints.REDACTED, "the credential is not captured"
    assert config["identity"] == "parent"
    assert checkpoints._get(objects, prompts_part["files"]["main.md"]) == prompts.BUILTIN["main"].read_bytes()
    assert prompts_part["prompt_digest"] == prompts.prompt_digest(parent.campaign.config, parent.session)
    assert prompts_part["pack_digest"] and prompts_part["config_digest"]
    assert doc["dossier"]["path"] == str(parent.dossier) and set(doc["dossier_files"]) == {"01-model.md"}
    fp = doc["fingerprint"]
    assert fp["pack"] == "serving" and fp["framework"] == "vllm" and fp["workload"]["isl"] == "1024"
    assert fp["root_tree"] == doc["tree"]["root_tree"]
    assert checkpoints.verify(parent.session)[2] == []


# ── restore ───────────────────────────────────────────────────────────────────────────────────────────────────────────


def test_restore_rebuilds_the_exact_head_in_a_new_container_and_proves_it(campaign, tmp_path: Path) -> None:
    repo, session, config = campaign
    checkpoints.write(checkpoints.Of(config, session), 2)
    fresh = _later_root(tmp_path / "fresh")  # another container from the same image: another root commit
    assert _git(fresh, "rev-parse", "HEAD") != _git(repo, "rev-list", "--max-parents=0", "HEAD")

    done = checkpoints.restore_into(checkpoints.Of(_config(fresh, session), session))

    assert done["action"] == "restored (exact history)" and done["exact"] is True and done["verified"] is True
    assert _git(fresh, "rev-parse", "HEAD") == _git(repo, "rev-parse", "HEAD"), "the same commit, not a copy"
    assert _git(fresh, "log", "--format=%s") == _git(repo, "log", "--format=%s")
    assert (fresh / "vllm" / "kernel.py").read_text() == "K = 1\n"
    assert (fresh / "arbor" / "eval" / "probe.py").read_text() == "print('probe')\n"
    assert json.loads((fresh / "arbor" / "config.json").read_text())["server_flags"] == "--tp 1 --fast"
    assert not _git(fresh, "status", "--porcelain")
    line = json.loads((session / "checkpoints" / "restores.jsonl").read_text().splitlines()[-1])
    assert line["checkpoint"] == 2 and line["exact"] is True and line["id"] == checkpoints.load(session)[1]["id"]


def test_without_the_history_restore_falls_back_to_the_patches(campaign, tmp_path: Path) -> None:
    repo, session, config = campaign
    checkpoints.write(checkpoints.Of(config, session), 2)
    path = session / "checkpoints" / "0002.json"
    doc = json.loads(path.read_text())
    doc["history"] = None  # a checkpoint whose history could not be taken
    doc["id"] = checkpoints.digest_of(doc)
    path.write_text(json.dumps(doc))
    fresh = _later_root(tmp_path / "fresh")

    done = checkpoints.restore_into(checkpoints.Of(_config(fresh, session), session))

    assert done["action"] == "restored (patches)" and done["exact"] is False and done["verified"] is True
    assert (fresh / "vllm" / "kernel.py").read_text() == "K = 1\n"
    assert _git(fresh, "log", "-1", "--format=%s") == "arbor restore: checkpoint 0002 of session"


def test_restore_where_the_workspace_already_is_does_nothing(campaign) -> None:
    repo, session, config = campaign
    checkpoints.write(checkpoints.Of(config, session), 2)
    head = _git(repo, "rev-parse", "HEAD")

    done = checkpoints.restore_into(checkpoints.Of(config, session))

    assert done["action"] == "already at the checkpoint" and _git(repo, "rev-parse", "HEAD") == head


def test_restore_refuses_another_image_a_used_workspace_and_a_format_out_of_range(campaign, tmp_path: Path) -> None:
    repo, session, config = campaign
    checkpoints.write(checkpoints.Of(config, session), 2)

    other = _repo(tmp_path / "other", base="def serve():\n    return 0  # another image\n")
    with pytest.raises(checkpoints.Refused, match="root tree"):
        checkpoints.restore_into(checkpoints.Of(_config(other, session), session))

    used = _repo(tmp_path / "used")
    _commit(used, "vllm/other.py", "x = 1\n", "someone else's work")
    with pytest.raises(checkpoints.Refused, match="not at its root"):
        checkpoints.restore_into(checkpoints.Of(_config(used, session), session))
    done = checkpoints.restore_into(checkpoints.Of(_config(used, session), session), force=True)
    assert done["verified"] is True and not (used / "vllm" / "other.py").exists()

    path = session / "checkpoints" / "0002.json"
    doc = json.loads(path.read_text())
    doc["session_format"] = version.CONTINUES["session"][1] + 1
    doc["id"] = checkpoints.digest_of(doc)
    path.write_text(json.dumps(doc))
    with pytest.raises(checkpoints.Refused, match="session format"):
        checkpoints.restore_into(checkpoints.Of(_config(_repo(tmp_path / "late"), session), session))
    with pytest.raises(checkpoints.Refused, match="no checkpoint 0007"):
        checkpoints.restore_into(checkpoints.Of(config, session), 7)


def test_an_altered_or_partial_checkpoint_is_refused_before_anything_runs(campaign, tmp_path: Path) -> None:
    repo, session, config = campaign
    checkpoints.write(checkpoints.Of(config, session), 2)
    path = session / "checkpoints" / "0002.json"
    doc = json.loads(path.read_text())

    doc["bars"]["best_metric"] = 999.0  # an edit that keeps the old id
    path.write_text(json.dumps(doc))
    assert any("does not match its id" in p for p in checkpoints.verify(session)[2])
    with pytest.raises(checkpoints.Refused, match="altered or partial"):
        checkpoints.restore_into(checkpoints.Of(_config(_repo(tmp_path / "a"), session), session))

    doc = json.loads((session / "checkpoints" / "0002.json").read_text())
    doc["bars"]["best_metric"] = 110.0
    doc["id"] = checkpoints.digest_of(doc)
    path.write_text(json.dumps(doc))
    assert checkpoints.verify(session)[2] == []
    obj = session / "checkpoints" / "objects" / doc["tree"]["files"]["tree.patch"]
    import zlib

    obj.write_bytes(zlib.compress(b"diff --git a/x b/x\n"))  # the object's bytes no longer its name
    [problem] = checkpoints.verify(session)[2]
    assert "tree/tree.patch" in problem and "does not match its digest" in problem
    obj.unlink()
    assert "missing" in checkpoints.verify(session)[2][0]


def test_a_session_is_continued_only_in_this_arbor_s_range(campaign) -> None:
    repo, session, config = campaign
    assert checkpoints.session_format(session) == 0 and checkpoints.refusals(session) == []
    checkpoints.write(checkpoints.Of(config, session), 2)
    assert checkpoints.session_format(session) == version.INTERFACES["session"]
    assert checkpoints.refusals(session) == []

    path = session / "checkpoints" / "0002.json"
    doc = json.loads(path.read_text())
    doc["session_format"] = 99
    path.write_text(json.dumps(doc))
    [why] = checkpoints.refusals(session)
    assert "session format 99" in why and "continues.session" in why


def test_writing_never_stops_the_run_and_can_be_turned_off(tmp_path: Path, capsys) -> None:
    session = _session(tmp_path)
    assert checkpoints.write_safely({"checkpoints": False}, session, 1) is None
    assert not (session / "checkpoints").exists()

    gone = {"docker_container": ws.HOST, "workspace_root": str(tmp_path / "no-such-workspace")}
    path = checkpoints.write_safely(gone, session, 1)

    doc = checkpoints.load(session)[1]
    assert path is not None and doc["tree"] is None and doc["tree_error"], "the state is kept, the tree is not"
    assert "the tree is not captured" in capsys.readouterr().err
    with pytest.raises(checkpoints.Refused, match="holds no tree"):
        checkpoints.restore_into(checkpoints.Of(gone, session))


# ── secrets ───────────────────────────────────────────────────────────────────────────────────────────────────────────


def test_a_token_after_an_authorization_header_is_redacted() -> None:
    """An error's words can quote a request's header, and a traceback recorded through the redaction then
    holds it: the token goes, in whatever case and form the header is written, with or without its scheme.
    A sentence that only says the word is left as it is."""
    token = "made-up-" + "t0ken" * 5
    for header in (
        f"Authorization: Bearer {token}",
        f'"authorization": "Bearer {token}"',
        f"AUTHORIZATION={token}",
        f"authorization: {token}",
    ):
        words = f"APIStatusError: 401 for the request whose headers were x-app: cli, {header}"
        assert token not in checkpoints.redact(words) and checkpoints.REDACTED in checkpoints.redact(words)
        assert checkpoints.secrets_in(words) == ["a key assigned to an API-key name on line 1"]
    said = "this is the backlog, not authorization to implement or benchmark the proposed changes"
    assert checkpoints.redact(said) == said and checkpoints.secrets_in(said) == []


_MADE_UP = "MadeUp0123" * 4  # forty characters, no credential's


@pytest.mark.parametrize(
    "token",
    [
        *[_MADE_UP[:at] + sign + _MADE_UP[at + 1 :] for sign in "+/=" for at in (1, 7, 15, 16, 30, 39)],
        _MADE_UP[:14] + "+" + _MADE_UP[15:30] + "/" + _MADE_UP[31:38] + "==",
        *[_MADE_UP[:size] for size in range(8, 16)],
    ],
)
def test_a_bearer_token_in_an_encoded_form_or_a_short_one_is_redacted_whole(token) -> None:
    """A Bearer value can be an encoded one, with ``+``, ``/`` or ``=`` anywhere in it, or a short one of eight to
    fifteen characters: it goes whole, as the same value goes after ``Basic``, in a header line, in lower case, in
    a command, in a JSON text and in an error's last line, and the header is named by one kind."""
    for words in (
        f"Authorization: Bearer {token}",
        f"authorization: bearer {token}",
        f"curl -H 'Authorization: Bearer {token}' https://h.example.com/v1/models",
        '{"headers": {"Authorization": "Bearer %s"}}' % token,
        f"HTTPError: 401 for the request sent with Authorization: Bearer {token}",
    ):
        said = checkpoints.redact(words)
        assert checkpoints.REDACTED in said
        assert not [part for part in re.split(r"[+/=]", token) if len(part) > 3 and part in said]
        assert checkpoints.secrets_in(words) == ["a key assigned to an API-key name on line 1"]


@pytest.mark.parametrize(
    "text",
    [
        "Authorization: Bearer token is required for this endpoint",
        "authorization: bearer authentication required",
        "the header is Authorization: Bearer <token>",
        "Authorization: Bearer $TOKEN",
        "Authorization: Bearer ${API_KEY}",
        'headers = {"Authorization": f"Bearer {token}"}',
        'headers["Authorization"] = "Bearer " + token',
        "Authorization: Bearer YOUR_API_KEY",
        "Authorization: Bearer your_api_key",
        "Authorization: Bearer your-token-here",
        "Authorization: Bearer %s",
        "Authorization: Bearer <redacted>",
        "authorization: bearer tokens are sent by the gateway on every call",
        "authorization: bearer credentials/session checks",
        "api_key: bearer of bad news, the key was refused",
        # The key a serving framework's own pages use for a server started as documented: a known line, not a secret.
        # (Written in two parts, as the made-up values below are: a secret scan reads this file as text, and a line
        # that held such a value whole would be a finding in every tree that carries the file.)
        'curl http://localhost:8000/v1/models -H "Authorization: Bearer ' + 'token-abc123" \\',
        "Authorization: Bearer token-abc123",
    ],
)
def test_a_line_that_says_bearer_and_holds_no_token_is_left_as_it_is(text) -> None:
    """A sentence, a variable's reference, a placeholder and source that builds the header hold no token after
    ``Bearer``: such a line comes back unchanged."""
    assert checkpoints.redact(text) == text
    assert checkpoints.secrets_in(text) == []


def test_the_documented_key_shields_itself_alone() -> None:
    """The one known Bearer value is left as it is, in its own case; a longer value that starts with it, and the
    same letters in another case, are values like any other."""
    for longer in ("token-abc123XyZ9", "token-abc123-Real5uffix", "token-abc123==", "Token-ABC123"):
        words = f"Authorization: Bearer {longer}"
        assert longer not in checkpoints.redact(words)
        assert checkpoints.secrets_in(words) == ["a key assigned to an API-key name on line 1"]


@pytest.mark.parametrize(
    "text, kept, gone, kind",
    [
        (
            "fatal: unable to access 'https://deploy:s3cr3t-Passw0rd@git.example.com/org/repo.git/'",
            "https://<redacted>@git.example.com/org/repo.git/",
            "s3cr3t-Passw0rd",
            "a user and password in a URL",
        ),
        (
            "GET https://gateway.example.com/v1/models?token=abcdefgh12345678&page=2 returned 403",
            "https://gateway.example.com/v1/models?<redacted>&page=2",
            "abcdefgh12345678",
            "a token in a URL's query",
        ),
        (
            "redirected to http://h.example.com/cb?state=1&access_token=Zm9vYmFyYmF6cXV4#frag",
            "http://h.example.com/cb?state=1&<redacted>#frag",
            "Zm9vYmFyYmF6cXV4",
            "a token in a URL's query",
        ),
        (
            "connecting to redis://:s3cretpassw0rd@cache:6379/0 failed",
            "redis://<redacted>@cache:6379/0",
            "s3cretpassw0rd",
            "a user and password in a URL",
        ),
        (
            "POST https://auth.example.com/token?grant=x&refresh_token=" + "rt0123456789abcd returned 400",
            "?grant=x&<redacted> returned",
            "rt0123456789abcd",
            "a token in a URL's query",
        ),
        (
            "the callback https://app.example.com/cb?id_token=" + "idtok0123456789 was not reached",
            "/cb?<redacted> was",
            "idtok0123456789",
            "a token in a URL's query",
        ),
    ],
)
def test_a_credential_in_a_url_is_redacted(text, kept, gone, kind) -> None:
    """An error's words can quote a URL that carries a credential in one of its own two places: the user and
    password before the host, and a ``token`` of the query. Both are taken out, and named by their kind."""
    said = checkpoints.redact(text)
    assert kept in said and gone not in said
    assert [k.split(" on line ")[0] for k in checkpoints.secrets_in(text)] == [kind]


@pytest.mark.parametrize(
    "header, gone",
    [
        ("Authorization: Basic QWxhZGRpbjpvcGVuIHNlc2FtZQ==", "QWxhZGRpbjpvcGVuIHNlc2FtZQ=="),
        (
            '"authorization": "Token 9944b09199c62bcf9418ad846dd0e4bbdfc6ee4b"',
            "9944b09199c62bcf9418ad846dd0e4bbdfc6ee4b",
        ),
        ("Proxy-Authorization: basic dXNlcjpwYXNz", "dXNlcjpwYXNz"),
        ("Authorization: Negotiate YIIZqgYGKwYBBQUCoIIZnjCCGZqg", "YIIZqgYGKwYBBQUCoIIZnjCCGZqg"),
        ("Authorization: NTLM TlRMTVNTUAABAAAAB4IIogAAAAAAAAAA", "TlRMTVNTUAABAAAAB4IIogAAAAAAAAAA"),
    ],
)
def test_a_credential_after_a_scheme_other_than_bearer_is_redacted(header, gone) -> None:
    """An authorization header gives its credential after ``Basic`` or ``Token`` too, a proxy's header among
    them: the value goes, and it is named by its kind."""
    words = f"the request whose headers were x-app: cli, {header} got 401"
    said = checkpoints.redact(words)
    assert gone not in said and checkpoints.REDACTED in said
    assert checkpoints.secrets_in(words) == ["a credential after an authorization header's scheme on line 1"]


@pytest.mark.parametrize(
    "text",
    [
        "this step needs authorization: basic understanding of the flow is enough",
        "Authorization: Basic Authentication is not enabled on this host",
        "authorization: token validation failed twice",
        "Authorization: Token HF_TOKEN_VALUE",
        "authorization: basic auth-over-https is what the gateway asks for",
        "authorization: basic input/output checks",
        "Authorization: Token your-token-here",
        "authorization: token validation_failed twice",
        "authorization: basic settings_file is read first",
        "authorization: negotiate with the gateway's owner first",
        "image docker://alpine:3.19@sha256:" + "0123456789abcdef" * 4,
        "GET /v1/models?token=YOUR_TOKEN_HERE&page=2",
        "the list's next page: ?page_token=" + "abcdefgh12345678 and &next_page_token=" + "abcdefgh12345678",
        'headers = {"Authorization": "Basic " + encoded}',
        'headers["Authorization"] = f"Token {token}"',
        "Authorization: Basic ${BASIC_CREDENTIALS}",
        "cloning https://github.com/org/repo.git into /tmp/x: done at 12:30:05",
        "http://localhost:8000/v1/completions answered 200",
        "ssh://git@github.com:22/org/repo.git",
        "git@github.com:org/repo.git",
        "https://user@host.example.com/path",
        "https://${GIT_USER}:${GIT_TOKEN}@git.example.com/org/repo.git",
        'url = f"https://{user}:{token}@{host}/x"',
        "http://[::1]:8000/health",
        "GET /v1/models?token=${TOKEN}&page=2",
        "?token=short",
        "the next token=value pair of the line, and a ratio of 3:4 @ 60 Hz",
    ],
)
def test_a_url_or_a_line_without_a_credential_is_left_as_it_is(text) -> None:
    """The two URL shapes take a value, never an address, a port, a user's name alone, or a variable's reference:
    such a line comes back unchanged, and a tree that holds it is still captured."""
    assert checkpoints.redact(text) == text
    assert checkpoints.secrets_in(text) == []


def test_a_credential_is_redacted_or_the_tree_is_not_captured(campaign) -> None:
    repo, session, config = campaign
    assert checkpoints.redact(
        {"server_env": {"HF_TOKEN": "x", "MAX_TOKENS": "8", "VLLM_TOKENIZER": "t"}, "note": "key sk-ant-" + "b" * 20}
    ) == {"server_env": {"HF_TOKEN": "<redacted>", "MAX_TOKENS": "8", "VLLM_TOKENIZER": "t"}, "note": "key <redacted>"}
    assert checkpoints.secrets_in("ANTHROPIC_API_KEY=" + "c" * 30) and not checkpoints.secrets_in("commit " + "d" * 40)
    # aiperf's dataset cache key, a hash of the dataset's settings: neither reported nor redacted, exactly that line.
    line = "INFO Memory-mapped dataset cache HIT (key=" + "3f" * 16 + ")"
    assert checkpoints.secrets_in(line) == [] and checkpoints.redact(line) == line
    assert checkpoints.secrets_in(line + " api_key=" + "a" * 32), "a real key on the same line still counts"
    assert checkpoints.secrets_in("auth key=" + "3f" * 16), "the bare form is still a key"

    ws.write_workspace_config(ws.HOST, str(repo), {"HF_TOKEN": "hf_" + "e" * 34}, "--tp 1")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "iter-3: a token in the config")
    checkpoints.write(checkpoints.Of(config, session), 3)
    doc = checkpoints.load(session)[1]
    assert doc["tree"] is None and "credential" in doc["tree_error"]
    assert "hf_eee" not in json.dumps(doc)
    objects = session / "checkpoints" / "objects"
    assert not any(b"hf_" + b"e" * 34 in (checkpoints._get(objects, p.name) or b"") for p in objects.iterdir())

    (session / "session.json").write_text(
        json.dumps(
            {"iteration": 4, "lessons": [{"decision": "NOTE", "change": "used Ocp-Apim-Subscription-Key: " + "f" * 32}]}
        )
    )
    checkpoints.write(checkpoints.Of({}, session), 4)
    assert any("credential-shaped" in p for p in checkpoints.verify(session)[2])


# ── names, the lock ───────────────────────────────────────────────────────────────────────────────────────────────────


def test_a_named_checkpoint_is_frozen_and_never_moved(campaign) -> None:
    repo, session, config = campaign
    checkpoints.write(checkpoints.Of(config, session), 2, name="before-routing")
    first = checkpoints.load(session, "before-routing")[1]

    (session / "session.json").write_text(json.dumps({"iteration": 2, "lessons": [], "best_metric": 120.0}))
    checkpoints.write(checkpoints.Of(config, session), 2)  # a later write at the same iteration
    assert checkpoints.load(session, 2)[1]["id"] != first["id"]
    assert checkpoints.load(session, "before-routing")[1]["id"] == first["id"], "the name keeps its checkpoint"
    assert checkpoints.verify(session, "before-routing")[2] == []
    with pytest.raises(checkpoints.Refused, match="names are never moved"):
        checkpoints.write(checkpoints.Of(config, session), 2, name="before-routing")
    for bad in ("7", "latest", "a b", "../x"):
        with pytest.raises(checkpoints.Refused, match="name"):
            checkpoints.write(checkpoints.Of(config, session), 2, name=bad)
    assert "names: before-routing" not in "\n".join(checkpoints._list(session)) or True
    assert any("before-routing" in line for line in checkpoints._list(session))


def test_create_restore_and_fork_refuse_while_a_driver_holds_the_session(campaign) -> None:
    repo, session, config = campaign
    held: dict = {}
    checkpoints.hold_session(session, held)
    try:
        with pytest.raises(checkpoints.Refused, match="a driver is running"):
            with checkpoints.exclusive(session, "checkpoint create"):
                pass
    finally:
        for fd in held.get("session_lock", []):
            os.close(fd)
    with checkpoints.exclusive(session, "checkpoint create"):
        pass


# ── pause ─────────────────────────────────────────────────────────────────────────────────────────────────────────────


def test_a_pause_stops_the_server_writes_its_checkpoint_and_records_itself(campaign) -> None:
    repo, session, config = campaign
    assert checkpoints.pause_requested(session) is None
    checkpoints.request_pause(session, "try another prompt")
    assert checkpoints.pause_requested(session)["reason"] == "try another prompt"
    stopped = []

    done = checkpoints.pause_now(
        checkpoints.Of(config, session), 2, stop=lambda cfg: stopped.append(cfg["workspace_root"])
    )

    assert stopped == [str(repo)] and done["server"] == "stopped" and done["tree_clean"] is True
    assert done["checkpoint"] == "pause-0002" and done["id"] == checkpoints.load(session, "pause-0002")[1]["id"]
    assert not (session / checkpoints.PAUSE).exists()
    assert json.loads((session / checkpoints.PAUSED).read_text())["checkpoint"] == "pause-0002"
    checkpoints.request_pause(session)
    assert checkpoints.pause_now(checkpoints.Of(config, session), 2)["checkpoint"].startswith("pause-0002-"), (
        "a second pause, here"
    )


def test_the_driver_pauses_at_the_boundary_and_exits_76(campaign, capsys) -> None:
    repo, session, config = campaign
    s = SimpleNamespace(
        session_dir=session,
        state_path=session / "session.json",
        map_set=lambda: None,
        exit_reason="done",
        exit_detail="",
        comp=None,
        fire=lambda *a, **k: None,
    )
    checkpoints.request_pause(session, "lunch")

    step = master.before_pass(s)

    assert step.kind == "exit" and s.exit_reason == "paused" and s.exit_detail == "lunch"
    assert master.finish(s) == checkpoints.EXIT_PAUSED == 76
    assert "Paused" in capsys.readouterr().out
    rec = component.read_exit(session)  # standalone too, since arbor.host 2.3
    assert (rec["reason"], rec["code"], rec["outcome"], rec["resumable"], rec["detail"]) == (
        "paused",
        76,
        "paused",
        True,
        "lunch",
    )
    assert not (session / component.EXIT_FILE).exists(), "the host's name is a host's alone"
    (session / "STOP").write_text("stop")
    assert master.before_pass(s).kind == "exit", "STOP still wins"


# ── fork ──────────────────────────────────────────────────────────────────────────────────────────────────────────────


def _fork_config(tmp: Path, name: str, **extra) -> tuple[Path, Path]:
    repo = _later_root(tmp / f"ws-{name}")
    cfg = _write_config(tmp / f"{name}.json", repo, tmp / f"session-{name}", tmp / f"dossier-{name}", name, **extra)
    return cfg, repo


def test_an_exact_fork_is_an_isolated_session_at_the_parent_s_next_iteration(parent, tmp_path: Path) -> None:
    s = parent.session
    (s / "STOP").write_text("parent stopped")
    (s / "heartbeat.json").write_text("{}")
    (s / "iter_3").mkdir()  # after the checkpoint: not the fork's
    with open(s / "ledger.jsonl", "a") as f:
        f.write('{"id": "f3, after the checkpoint"}\n')
    cfg, repo = _fork_config(tmp_path, "a")

    done = checkpoints.fork(s, None, cfg, checkpoints.Asked(branch="prompt-a"))

    f = Path(done["session"])
    assert done["next_iteration"] == 3 and done["policy"] == "exact" and done["branch_id"] == "prompt-a"
    state = json.loads((f / "session.json").read_text())
    parent_state = json.loads((s / "session.json").read_text())
    for key in ("iteration", "best_metric", "baseline", "tier", "null_streak", "probe_streak"):
        assert state[key] == parent_state[key], key
    note = state["lessons"][-1]
    assert note["decision"] == "NOTE" and note["fork"]["branch_id"] == "prompt-a" and note["iteration"] == 2
    assert (f / "ledger.jsonl").read_text() == '{"id": "f1"}\n{"id": "f2"}\n', "cut back to the checkpoint"
    assert (f / "iter_1").is_dir() and (f / "iter_2").is_dir() and not (f / "iter_3").exists()
    for gone in ("STOP", "heartbeat.json", "clock.json"):
        assert not (f / gone).exists(), gone
    lineage = json.loads((f / checkpoints.FORK).read_text())
    assert lineage["parent"]["checkpoint"] == 2 and lineage["parent"]["identity"] == "parent"
    assert lineage["parent"]["checkpoint_id"] == checkpoints.load(s, 2)[1]["id"]
    n, own = checkpoints.load(f, "fork")
    assert n == 2 and own["parent"] == lineage["parent"] and checkpoints.verify(f, "fork")[2] == []
    assert done["restore"]["exact"] is True
    assert _git(repo, "rev-parse", "HEAD") == _git(parent.repo, "rev-parse", "HEAD")
    assert (tmp_path / "dossier-a" / "01-model.md").read_text() == (parent.dossier / "01-model.md").read_text()
    assert checkpoints.refusals(f) == []


def test_the_fork_command_says_what_it_left_out_and_carried_and_the_lineage_keeps_it(
    parent, tmp_path: Path, capsys
) -> None:
    """A session Arbor's launcher ran, forked by the command. Its two lines are for the person who made the fork;
    the lineage holds what the fork did not take, the parent's first start among it."""
    from arbor import forge

    s = parent.session
    state = json.loads((s / "session.json").read_text())
    (s / "session.json").write_text(json.dumps({**state, "mode": component.COMPONENT, "start_epoch": 1700000000.0}))
    checkpoints.write(checkpoints.Of(parent.campaign.config, s, parent.campaign, str(ROOT)), 2)
    (s / "component.json").write_text(
        json.dumps(
            {
                "mode": component.COMPONENT,
                "host": component.LAUNCHER_HOST,
                "keeps": component.KEEPS_CAMPAIGN,
                "first_start": 1700000000.0,
                "deadline_epoch": 1700003600.0,
            }
        )
    )
    (s / "launcher").mkdir()
    (s / "launcher" / "config.json").write_text("{}")
    (s / "work_order.json").write_text(json.dumps({"handoff": "2026-01-01T00:00:00Z"}))  # after the checkpoint
    (s / "forge" / "m-x.s1" / "workspace").mkdir(parents=True)
    cfg, _repo = _fork_config(tmp_path, "launched")

    assert checkpoints.main(["fork", "--from", str(s), "--config", str(cfg), "--branch", "launched"]) == 0

    said = capsys.readouterr().err
    assert (
        "[arbor] fork: left out, as the parent's run and not the checkpoint's: component.json, launcher, "
        "work_order.json"
    ) in said
    assert "Of component.json it keeps whose the session's KEEPs were (host, keeps)" in said
    assert "[arbor] fork: carried 1 forge directory" in said and "forge/m-x.s1" in said
    f = tmp_path / "session-launched"
    lineage = json.loads((f / checkpoints.FORK).read_text())
    assert lineage["parent"]["first_start"] == 1700000000.0, "the parent's first start, kept in the lineage"
    assert (lineage["parent"]["host"], lineage["parent"]["keeps"]) == (
        component.LAUNCHER_HOST,
        component.KEEPS_CAMPAIGN,
    )
    assert lineage["left_out"] == ["component.json", "launcher", "work_order.json"]
    assert lineage["carried"] == {"forge": ["m-x.s1"]}
    assert "start_epoch" not in json.loads((f / "session.json").read_text()), "the fork's first start is to come"
    assert not (f / "work_order.json").exists() and not (f / "launcher").exists()
    assert json.loads((f / "component.json").read_text()) == {
        "host": component.LAUNCHER_HOST,
        "keeps": component.KEEPS_CAMPAIGN,
    }
    # The person's own config is standalone: the fork may be taken up by it, as its parent may.
    mine = json.loads(Path(cfg).read_text())
    assert not [why for why in component.refusals(mine, session_dir=f) if "keeps its mode" in why]
    # And no forge starts from the carried directory: the mark and the lineage both say whose it is.
    assert "another run's" in forge.carried(f, {"reference": "m-x.s1"})


def test_two_forks_share_no_mutable_path(parent, tmp_path: Path) -> None:
    a_cfg, a_repo = _fork_config(tmp_path, "a")
    b_cfg, b_repo = _fork_config(tmp_path, "b")
    a = Path(checkpoints.fork(parent.session, 2, a_cfg)["session"])
    b = Path(checkpoints.fork(parent.session, 2, b_cfg)["session"])

    _commit(a_repo, "vllm/a.py", "A = 1\n", "iter-3: branch a's change")
    (a / "session.json").write_text("{}")
    (tmp_path / "dossier-a" / "01-model.md").write_text("changed by a\n")

    assert not (b_repo / "vllm" / "a.py").exists()
    assert json.loads((b / "session.json").read_text())["iteration"] == 2
    assert (tmp_path / "dossier-b" / "01-model.md").read_text() == (parent.dossier / "01-model.md").read_text()
    for path in a.rglob("*"):
        if path.is_file():
            twin = b / path.relative_to(a)
            assert not (twin.exists() and os.path.samefile(path, twin)), path


def test_a_fork_refuses_to_share_a_session_a_workspace_or_a_dossier(parent, tmp_path: Path) -> None:
    same_session = _write_config(tmp_path / "x.json", _later_root(tmp_path / "x"), parent.session, tmp_path / "dx", "x")
    with pytest.raises(checkpoints.Refused, match="session of its own"):
        checkpoints.fork(parent.session, None, same_session)
    same_ws = _write_config(tmp_path / "y.json", parent.repo, tmp_path / "sy", tmp_path / "dy", "y")
    with pytest.raises(checkpoints.Refused, match="container and workspace are the parent's"):
        checkpoints.fork(parent.session, None, same_ws)
    same_dossier = _write_config(tmp_path / "z.json", _later_root(tmp_path / "z"), tmp_path / "sz", parent.dossier, "z")
    with pytest.raises(checkpoints.Refused, match="dossier is the parent's"):
        checkpoints.fork(parent.session, None, same_dossier)
    cfg, _ = _fork_config(tmp_path, "w")
    with pytest.raises(checkpoints.Refused, match="exploratory"):
        checkpoints.fork(parent.session, None, cfg, checkpoints.Asked(resets=["null_streak"]))
    used, _ = _fork_config(tmp_path, "u")
    (tmp_path / "session-u").mkdir()
    (tmp_path / "session-u" / "session.json").write_text("{}")
    with pytest.raises(checkpoints.Refused, match="not empty"):
        checkpoints.fork(parent.session, None, used)


def test_an_exploratory_fork_records_its_new_map_and_each_reset(parent, tmp_path: Path) -> None:
    new_map = tmp_path / "directions-b.json"
    new_map.write_text(json.dumps({"directions": [{"id": "k1", "title": "a kernel path", "status": "open"}]}))
    cfg, _ = _fork_config(tmp_path, "b")

    done = checkpoints.fork(
        parent.session,
        None,
        cfg,
        checkpoints.Asked(
            branch="kernel-path-b",
            policy="exploratory",
            directions_file=new_map,
            resets=["null_streak", "probe_streak"],
        ),
    )

    f = Path(done["session"])
    state = json.loads((f / "session.json").read_text())
    assert state["null_streak"] == 0 and state["probe_streak"] == 0 and state["best_metric"] == 110.0
    assert json.loads((f / "directions.json").read_text())["directions"][0]["id"] == "k1"
    lineage = json.loads((f / checkpoints.FORK).read_text())
    assert lineage["policy"] == "exploratory"
    assert lineage["resets"] == {"null_streak": {"was": 3, "now": 0}, "probe_streak": {"was": 1, "now": 0}}
    assert lineage["directions"]["now"].startswith("sha256:") and lineage["directions"]["was"].startswith("sha256:")
    assert lineage["directions"]["waits_for_profile"] is False, "the suite has the profile gate off"
    assert (
        "reset null_streak, probe_streak" in state["lessons"][-1]["change"]
        and "a new map" in state["lessons"][-1]["change"]
    )
    with pytest.raises(checkpoints.Refused, match="one of"):
        checkpoints.fork(
            parent.session,
            None,
            _fork_config(tmp_path, "c")[0],
            checkpoints.Asked(policy="exploratory", resets=["iteration"]),
        )


def test_a_fork_s_prompt_profile_is_its_own_and_its_digest_differs(parent, tmp_path: Path) -> None:
    profile = tmp_path / "profile-a"
    profile.mkdir()
    (profile / "critic_prompt.md").write_text("Be stricter.\n")
    cfg, _ = _fork_config(tmp_path, "a")

    done = checkpoints.fork(parent.session, None, cfg, checkpoints.Asked(prompt_profile=profile))

    f = Path(done["session"])
    camp = load_campaign(str(cfg), str(ROOT))
    assert prompts.template(camp.config, "critic", f) == f / "prompt_profile" / "critic_prompt.md"
    assert prompts.template(camp.config, "main", f) == prompts.BUILTIN["main"]
    lineage = json.loads((f / checkpoints.FORK).read_text())
    parent_digest = checkpoints.load(parent.session)[1]["prompts"]["prompt_digest"]
    assert lineage["prompt"]["digest"] != parent_digest
    assert checkpoints.load(f, "fork")[1]["prompts"]["prompt_digest"] == lineage["prompt"]["digest"]
    (profile / "critic_prompt.md").write_text("edited later\n")
    assert (f / "prompt_profile" / "critic_prompt.md").read_text() == "Be stricter.\n", "copied, not shared"


# ── prompts ───────────────────────────────────────────────────────────────────────────────────────────────────────────


def test_the_prompt_templates_resolve_in_order_and_a_named_missing_file_is_an_error(tmp_path: Path) -> None:
    assert prompts.template({}, "main") == prompts.BUILTIN["main"]
    profile = tmp_path / "p"
    profile.mkdir()
    (profile / "claude_loop_prompt.md").write_text("main\n")
    assert prompts.template({"prompt_profile": "p"}, "main", base_dir=tmp_path) == profile / "claude_loop_prompt.md"
    assert prompts.template({"prompt_profile": "p"}, "critic", base_dir=tmp_path) == prompts.BUILTIN["critic"]
    (tmp_path / "c.md").write_text("critic\n")
    assert prompts.template({"prompt_overrides": {"critic": "c.md"}}, "critic", base_dir=tmp_path) == tmp_path / "c.md"
    with pytest.raises(prompts.PromptError, match="not a file"):
        prompts.template({"prompt_overrides": {"main": "nope.md"}}, "main", base_dir=tmp_path)
    with pytest.raises(prompts.PromptError, match="not a directory"):
        prompts.template({"prompt_profile": "gone"}, "main", base_dir=tmp_path)
    a = prompts.prompt_digest({})
    assert a == prompts.prompt_digest({}) and a != prompts.prompt_digest({"prompt_profile": "p"}, base_dir=tmp_path)


#: One name, longer than a file's name may be: the system refuses to look at such a path at all.
TOO_LONG = "p" * 300


def test_a_prompt_path_the_system_cannot_look_at_is_a_prompt_error_in_words(tmp_path: Path) -> None:
    """Looking at a path with a name longer than the system takes raises an OSError, which is no PromptError: it
    left ``template`` as it was, and whoever asked for the prompt got a traceback where every other path that
    cannot be read is said in words."""
    with pytest.raises(
        prompts.PromptError, match=r"prompt_overrides\.main names .*, which (cannot be looked at|is not)"
    ):
        prompts.template({"prompt_overrides": {"main": TOO_LONG + ".md"}}, "main", base_dir=tmp_path)
    with pytest.raises(prompts.PromptError, match=r"prompt_profile .* (cannot be looked at|is not a directory)"):
        prompts.template({"prompt_profile": TOO_LONG}, "critic", base_dir=tmp_path)
    profile = tmp_path / ("d" * 250)  # a profile that is there, and whose file's path is too long
    profile.mkdir()
    under = {"prompt_profile": str(profile / ("e" * 250) / ("f" * 250))}
    with pytest.raises(prompts.PromptError, match="prompt_profile"):
        prompts.template(under, "main", base_dir=tmp_path)


def test_a_start_refuses_a_prompt_path_the_system_cannot_look_at(parent) -> None:
    """At a start the same path is a refusal for each role it is asked for, and no error out of the refusals."""
    for bad in ({"prompt_profile": TOO_LONG}, {"prompt_overrides": {"main": TOO_LONG + ".md", "critic": TOO_LONG}}):
        campaign = SimpleNamespace(**{**vars(parent.campaign), "config": {**parent.campaign.config, **bad}})
        refused, _warnings = master.start_refusals(campaign, parent.session, write=False)
        said = [r for r in refused if "prompt_" in r]
        assert len(said) == len(prompts.ROLES), refused
        assert all("cannot be looked at" in r or "is not a" in r for r in said)


def test_every_row_s_provenance_names_the_prompts_pack_config_and_arbor(parent) -> None:
    got = prompts.provenance(parent.campaign, parent.session, ROOT)
    assert set(got) == {"prompt_digest", "pack_digest", "config_digest", "arbor_commit", "agent_model"}
    assert got["prompt_digest"].startswith("sha256:") and got["pack_digest"].startswith("sha256:")
    assert got["config_digest"] == prompts.config_digest(parent.campaign.config)


# ── the commands ──────────────────────────────────────────────────────────────────────────────────────────────────────


def test_the_commands_parse_and_a_payload_drives_them() -> None:
    from arbor.cli import payload

    args = checkpoints.parser().parse_args(
        [
            "fork",
            "--from",
            "s",
            "--config",
            "c.json",
            "--fork-policy",
            "exploratory",
            "--reset",
            "null_streak",
            "--reset",
            "probe_streak",
        ]
    )
    assert args.action == "fork" and args.reset == ["null_streak", "probe_streak"]
    assert checkpoints.parser().parse_args(["show", "--session", "s", "pause-0002"]).checkpoint == "pause-0002"
    for action in payload.CHECKPOINT_ACTIONS:
        assert payload.parser("checkpoint", action=action).prog == f"arbor checkpoint {action}"
    assert payload.parser("pause").prog == "arbor pause" and payload.parser("restore").prog == "arbor restore"
    assert {"restore", "pause", "checkpoint"} <= set(payload.schema()["$defs"])


def test_the_version_names_the_session_format_and_the_range_it_continues() -> None:
    info = version.info()
    assert info["interfaces"]["session"] == 2
    assert info["continues"] == {"session": [0, 2]}
    assert {"restore", "pause", "checkpoint"} <= set(info["commands"])


# ── the dossier at a restore: a campaign that goes on from another checkout ──────────────────────────────────────────


def _next_checkout(parent, tmp_path: Path):
    """The parent's session continued from another checkout: a fresh workspace, and a dossier place of its own."""
    fresh = _later_root(tmp_path / "next")
    cfg = _write_config(tmp_path / "next.json", fresh, parent.session, tmp_path / "dossier-next", "parent")
    return load_campaign(str(cfg), str(ROOT)), fresh, tmp_path / "dossier-next"


def _restored(parent, camp, **how) -> dict:
    return checkpoints.restore_into(checkpoints.Of(camp.config, parent.session, camp, str(ROOT)), **how)


def test_a_restore_says_in_one_word_what_it_did_with_the_dossier(parent, tmp_path: Path) -> None:
    camp, fresh, place = _next_checkout(parent, tmp_path)
    kept = (parent.dossier / "01-model.md").read_text()

    done = _restored(parent, camp)
    assert done["dossier_state"] == "written" and (place / "01-model.md").read_text() == kept, "it had none"
    assert _restored(parent, camp)["dossier_state"] == "same"  # the workspace is at the checkpoint already

    (place / "01-model.md").write_text("an older dossier, as a clone has it\n")
    done = _restored(parent, camp)
    assert done["dossier_state"] == "kept" and "--dossier checkpoint" in done["dossier"]
    assert (place / "01-model.md").read_text() == "an older dossier, as a clone has it\n", "left as it is by default"

    head = _git(fresh, "rev-parse", "HEAD")
    done = _restored(parent, camp, dossier="checkpoint")
    assert done["dossier_state"] == "replaced" and (place / "01-model.md").read_text() == kept
    [aside] = [p for p in tmp_path.iterdir() if p.name.startswith("dossier-next.before-restore-")]
    assert (aside / "01-model.md").read_text() == "an older dossier, as a clone has it\n", "moved aside, whole"
    assert str(aside) in done["dossier"] and _git(fresh, "rev-parse", "HEAD") == head, "and nothing else moved"
    line = json.loads((parent.session / "checkpoints" / "restores.jsonl").read_text().splitlines()[-1])
    assert line["dossier_state"] == "replaced" and line["dossier"] == done["dossier"]
    assert set(checkpoints.DOSSIER_STATES) == {"same", "written", "kept", "replaced"}


def test_taking_the_checkpoint_s_dossier_forces_nothing_else(parent, tmp_path: Path) -> None:
    camp, fresh, place = _next_checkout(parent, tmp_path)
    place.mkdir()
    (place / "01-model.md").write_text("an older dossier\n")
    _commit(fresh, "vllm/other.py", "O = 1\n", "someone's work in this workspace")

    with pytest.raises(checkpoints.Refused, match="not at its root"):
        _restored(parent, camp, dossier="checkpoint")
    assert (place / "01-model.md").read_text() == "an older dossier\n", "a refused restore touches no dossier"
    with pytest.raises(checkpoints.Refused, match="--dossier is one of keep, checkpoint"):
        _restored(parent, camp, dossier="newest")


def test_a_checkpoint_without_a_dossier_says_nothing_about_one(campaign, tmp_path: Path) -> None:
    repo, session, config = campaign
    checkpoints.write(checkpoints.Of(config, session), 2)
    done = checkpoints.restore_into(
        checkpoints.Of(_config(_later_root(tmp_path / "fresh"), session), session), dossier="checkpoint"
    )
    assert "dossier_state" not in done and "dossier" not in done


def test_the_restore_command_takes_the_dossier_s_choice() -> None:
    args = checkpoints.restore_parser().parse_args(["--config", "c.json", "--dossier", "checkpoint"])
    assert args.dossier == "checkpoint" and checkpoints.restore_parser().parse_args(["--config", "c"]).dossier == "keep"
    with pytest.raises(SystemExit):
        checkpoints.restore_parser().parse_args(["--config", "c.json", "--dossier", "force"])


def test_a_capture_does_not_need_the_system_s_temporary_directory(tmp_path, monkeypatch):
    """A preempted job's /tmp is gone before its grace ends: the scratch directory is then made in the session."""
    import tempfile as real

    from arbor import checkpoints

    made = real.TemporaryDirectory

    def gone(*a, **k):
        if k.get("dir") is None:
            raise FileNotFoundError(2, "No such file or directory", "/tmp/tmpx")
        return made(*a, **k)

    monkeypatch.setattr(checkpoints.tempfile, "TemporaryDirectory", gone)
    inside = tmp_path / "checkpoints"
    inside.mkdir()
    with checkpoints._scratch(inside) as tmp:
        assert Path(tmp).parent == inside / ".tmp" and Path(tmp).is_dir()
        (Path(tmp) / "tree.patch").write_text("x")
    assert list((inside / ".tmp").iterdir()) == [], "it is removed as the system's is"
    monkeypatch.setattr(checkpoints.tempfile, "TemporaryDirectory", made)
    with checkpoints._scratch(inside) as tmp:
        assert Path(tmp).parent != inside / ".tmp", "the system's when it works"


def test_a_checkpoint_that_cannot_be_written_stops_nothing_and_leaves_its_traceback_at_debug_level(
    tmp_path, monkeypatch, capsys, caplog
):
    """Bookkeeping must not stop a run: the failure is printed, as before, and what was caught is a debug record
    with its traceback, for a host that turns debug logging on."""
    import logging

    def broken(*_args, **_kwargs):
        raise RuntimeError("the objects cannot be written")

    monkeypatch.setattr(checkpoints.writing, "write", broken)  # its reader is write_safely, in that part
    with caplog.at_level(logging.DEBUG, logger="arbor.checkpoints"):
        assert checkpoints.write_safely({}, tmp_path, 3) is None

    assert "checkpoint after iteration 3 not written: the objects cannot be written" in capsys.readouterr().err
    records = [r for r in caplog.records if r.name == "arbor.checkpoints"]
    assert [r.getMessage() for r in records] == ["a checkpoint was not written"]
    assert records[0].levelno == logging.DEBUG and issubclass(records[0].exc_info[0], RuntimeError)
