# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A service keeps every schema written to it, reads the one a read names, and exports in write order."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import pytest

from hyperloom_kb import RemoteClient, RemoteClientError, RemoteConfig
from hyperloom_kb.schema import (
    Experience,
    ExperienceDeclaration,
    ExperienceStatus,
    FieldDeclaration,
    FieldKind,
    FieldRole,
    ObjectiveDeclaration,
    Provenance,
)
from hyperloom_kb.experience_service import ExperienceHTTPService, HTTPServiceConfig
from hyperloom_kb.remote import ReadQuery
from hyperloom_kb.http_service import ServiceSettings, create_http_server
from hyperloom_kb.identity import derive_experience_id
from hyperloom_kb.database import Database
from hyperloom_kb.tests.conftest import fresh_database

LOCAL_TOKEN = "local-token"
NOW = datetime(2026, 9, 29, tzinfo=timezone.utc)


def _declaration(objective: str = "throughput@v1") -> ExperienceDeclaration:
    return ExperienceDeclaration(
        objectives=(ObjectiveDeclaration(objective, "Maximize throughput."),),
        identity=(FieldDeclaration("model", "Model."),),
        baseline=(FieldDeclaration("config", "Baseline.", group=True),),
        change=(
            FieldDeclaration("knob", "Knob.", group=True),
            FieldDeclaration("summary", "What changed.", role=FieldRole.SUMMARY),
            FieldDeclaration("artifact", "A file the change produced.", kind=FieldKind.FILE),
        ),
        outcome=(
            FieldDeclaration("decision", "Decision.", role=FieldRole.DECISION, values=("keep", "revert")),
            FieldDeclaration("value", "Throughput.", kind=FieldKind.NUMBER, role=FieldRole.MEASUREMENT),
        ),
        reflection=(FieldDeclaration("text", "Reflection.", kind=FieldKind.TEXT),),
    )


def _experience(schema: ExperienceDeclaration, seq: int, *, run_id: str = "local-run") -> Experience:
    return Experience(
        id=derive_experience_id("schema-test", run_id, seq),
        run_id=run_id,
        seq=seq,
        created_at=NOW,
        completed_at=NOW,
        identity={"model": "qwen3"},
        objective=schema.objectives[0].id,
        baseline={"config": "default"},
        provenance=Provenance("schema-test", "1"),
        schema_ref=schema.schema_ref,
        status=ExperienceStatus.COMPLETE,
        rationale={"reasoning": f"Try knob {seq}."},
        change={"knob": f"knob_{seq}", "summary": f"Set knob {seq}."},
        outcome={"decision": "keep", "value": 110.0 + seq},
        reflection={"text": "Measured."},
    )


def _service(
    home: Path, schema: ExperienceDeclaration, token: str, *, database: Database | None = None, name: str = ""
) -> ExperienceHTTPService:
    return ExperienceHTTPService(
        HTTPServiceConfig(home, token, name=name), schema, None, database=database or fresh_database()
    )


@contextmanager
def _serving(app: ExperienceHTTPService) -> Iterator[str]:
    server = create_http_server(app, "127.0.0.1", 0)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05})
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _client(url: str, token: str, tmp_path: Path) -> RemoteClient:
    return RemoteClient(RemoteConfig(url, token, spool_root=tmp_path / "spool"))


def _ids(client: RemoteClient) -> set[str]:
    return {str(item["experience_id"]) for item in client.list_experiences().items}


def test_a_kb_keeps_its_identity_in_its_database(tmp_path: Path) -> None:
    database = fresh_database()
    first = _service(tmp_path / "local", _declaration(), LOCAL_TOKEN, database=database, name="laptop")
    restarted = _service(tmp_path / "local", _declaration(), LOCAL_TOKEN, database=database)
    other_database = _service(tmp_path / "local", _declaration(), LOCAL_TOKEN)
    with _serving(first) as local_url:
        health = _client(local_url, LOCAL_TOKEN, tmp_path).health()

    assert (health["kb_id"], health["name"]) == (first.kb_id, "laptop")
    assert restarted.kb_id == first.kb_id
    assert other_database.kb_id != first.kb_id


def test_a_workspace_that_switched_schema_keeps_both(tmp_path: Path) -> None:
    first, second = _declaration(objective="first@v1"), _declaration(objective="second@v1")
    database = fresh_database()
    with _serving(_service(tmp_path / "local", first, LOCAL_TOKEN, database=database)) as local_url:
        _client(local_url, LOCAL_TOKEN, tmp_path).write(_experience(first, 1, run_id="run-1"), declaration=first)
    # The workspace now runs the second schema; its service restarts with it as the default.
    with _serving(_service(tmp_path / "local", second, LOCAL_TOKEN, database=database)) as local_url:
        local = _client(local_url, LOCAL_TOKEN, tmp_path)
        local.write(_experience(second, 1, run_id="run-2"), declaration=second)
        first_ids = {str(item["experience_id"]) for item in local.list_experiences(schema_ref=first.schema_ref).items}
        health = local.health()

    assert health["schema_ref"] == second.schema_ref
    assert health["schemas"] == {first.schema_ref: 1, second.schema_ref: 1}
    assert first_ids == {_experience(first, 1, run_id="run-1").id}


def test_a_write_of_an_unregistered_schema_needs_its_declaration(tmp_path: Path) -> None:
    other = _declaration(objective="other@v1")
    with _serving(_service(tmp_path / "local", _declaration(), LOCAL_TOKEN)) as local_url:
        local = _client(local_url, LOCAL_TOKEN, tmp_path)
        with pytest.raises(RemoteClientError, match="not registered; write it with its declaration"):
            local.write(_experience(other, 0))
        with pytest.raises(RemoteClientError, match="does not derive"):
            local.write(_experience(other, 0), declaration=_declaration())
        written = local.write(_experience(other, 0), declaration=other)
        assert written.status == "created"


def test_a_spooled_write_of_a_new_schema_is_accepted_when_the_service_returns(tmp_path: Path) -> None:
    other = _declaration(objective="other@v1")
    home = tmp_path / "local"
    app = _service(home, _declaration(), LOCAL_TOKEN)
    server = create_http_server(app, "127.0.0.1", 0)
    url = f"http://127.0.0.1:{server.server_address[1]}"
    server.server_close()
    offline = _client(url, LOCAL_TOKEN, tmp_path)
    assert offline.publish(_experience(other, 0), declaration=other).status == "spooled"

    with _serving(_service(home, _declaration(), LOCAL_TOKEN)) as local_url:
        flushed = _client(local_url, LOCAL_TOKEN, tmp_path).flush_spool()

    assert [result.status for result in flushed] == ["created"]


def test_reads_search_the_schema_they_name(tmp_path: Path) -> None:
    other = _declaration(objective="other@v1")
    with _serving(_service(tmp_path / "local", _declaration(), LOCAL_TOKEN)) as local_url:
        local = _client(local_url, LOCAL_TOKEN, tmp_path)
        local.write(_experience(other, 0), declaration=other)
        default = local.read(ReadQuery("Pick a knob.", {}))
        named = local.read(ReadQuery("Pick a knob.", {}, schema_ref=other.schema_ref))

    # The default schema holds nothing; the named one holds an Experience, and reads plan through a planner.
    assert (default.status, default.warnings) == ("completed", ())
    assert named.status == "unavailable"
    assert "read_service_unconfigured" in named.warnings


def test_export_pages_complete_records_in_write_order(tmp_path: Path) -> None:
    schema = _declaration()
    written = [_experience(schema, seq) for seq in (2, 0, 1)]
    with _serving(_service(tmp_path / "local", schema, LOCAL_TOKEN)) as local_url:
        local = _client(local_url, LOCAL_TOKEN, tmp_path)
        for experience in written:
            local.write(experience)
        first = local.export_page(limit=2)
        rest = local.export_page(after=first.next_cursor, limit=2)
        with pytest.raises(RemoteClientError, match="HTTP 400"):
            local.export_page(limit=101)

    exported = [Experience.from_dict(item["experience"]) for item in (*first.items, *rest.items)]
    assert exported == written
    assert (first.has_more, rest.has_more) == (True, False)


def test_settings_digest_changes_with_what_the_service_does_not_with_spelling() -> None:
    gateway = {"ANTHROPIC_BASE_URL": "https://gateway.example", "ANTHROPIC_API_KEY": "key", "CLAUDE_MODEL": "m"}
    aliased = {**gateway, "ANTHROPIC_AUTH_TOKEN": "key"}
    headed = {**gateway, "ANTHROPIC_CUSTOM_HEADERS": "Ocp-Apim-Subscription-Key: key"}
    other_model = {**gateway, "CLAUDE_MODEL": "other"}

    assert ServiceSettings.from_env(aliased).digest() == ServiceSettings.from_env(gateway).digest()
    assert ServiceSettings.from_env(headed).digest() != ServiceSettings.from_env(gateway).digest()
    assert ServiceSettings.from_env(other_model).digest() != ServiceSettings.from_env(gateway).digest()
