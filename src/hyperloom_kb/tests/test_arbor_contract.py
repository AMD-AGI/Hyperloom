# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Arbor's arbor-v1 schema, copied into fixtures/arbor at ARBOR_COMMIT, collects and syncs through this package."""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from hyperloom_kb import (
    PACKAGED_DECLARATION,
    ExperienceHTTPService,
    HTTPServiceConfig,
    RemoteClient,
    RemoteConfig,
    RemoteExperienceKB,
    create_http_server,
    file_ref,
    load_declaration,
)
from hyperloom_kb.collect import collect, load_mapping
from hyperloom_kb.tests.conftest import fresh_database

ARBOR = Path(__file__).with_name("fixtures") / "arbor"
MAPPING = ARBOR / "mappings" / "arbor-v1.yaml"
DECLARATION = ARBOR / "declarations" / "arbor-v1.yaml"
# The AMD-AGI/Arbor commit fixtures/arbor was copied at, and the schema_ref its declaration hashes to.
ARBOR_COMMIT = "a95813cd2190d00d7e93d75dc2da7a59bbe610b6"
ARBOR_SCHEMA_REF = "schema:sha256:b8635d5f135e89520ac3cec3cda1081294bb6adc18b34ec85743a64075a63cd2"
UNIT_ID = "c8-test/iter_1"
PATCH = "--- a/vllm/config.py\n+++ b/vllm/config.py\n@@ -1 +1 @@\n-max_num_seqs = 128\n+max_num_seqs = 256\n"
LOCAL_TOKEN = "local-token"
GLOBAL_TOKEN = "global-token"


def arbor_raw_document(directory: Path, patch: str = PATCH) -> Path:
    """One gated iteration as Arbor exports it, naming its files relative to the document, not by absolute path."""

    directory.mkdir(parents=True, exist_ok=True)
    (directory / "patch.diff").write_text(patch, encoding="utf-8")
    (directory / "bench_output.json").write_text('{"total_throughput_per_gpu": 110.0}\n', encoding="utf-8")
    unit = {
        "unit_id": UNIT_ID,
        "kind": "framework",
        "workload_kind": "serving",
        "run_id": "inference:agentx:mi355x:vllm:fp4:testmodel:c8:tp1:tput@1794000000",
        "seq": 1,
        "created_at": "2026-11-06T21:21:40.000Z",
        "completed_at": "2026-11-06T21:36:40.000Z",
        "objective": "total_throughput_per_gpu@v1",
        "identity": {
            "gpu": "mi355x",
            "num_gpus": 1.0,
            "image": "sha256:" + "a" * 64,
            "model": "org/TestModel",
            "precision": "fp4",
            "framework": "vllm",
            "bench": "agentx",
        },
        "baseline": {"best_before": 100.0},
        "rationale": {"reasoning": "ASSUMPTION h1 [open]: more seqs help"},
        "change": {"summary": "[A1] m-dir step 1 (WIN): raise max-num-seqs", "patch": "patch.diff"},
        "outcome": {"decision": "KEEP", "total_throughput_per_gpu": 110.0},
        "raw_logs": ["bench_output.json", "patch.diff"],
        "provenance": {"source_ref": f"arbor:{UNIT_ID}"},
    }
    document = directory / "arbor-kb-export.json"
    document.write_text(json.dumps({"format": "arbor-kb-export.v1", "session": {}, "units": [unit]}), encoding="utf-8")
    return document


def test_arbor_s_declaration_is_the_pinned_schema() -> None:
    assert load_declaration(DECLARATION).schema_ref == ARBOR_SCHEMA_REF


def test_arbor_s_mapping_loads_and_writes_the_pinned_schema() -> None:
    mapping = load_mapping(MAPPING)

    assert (mapping.declaration.schema_ref, mapping.producer.name) == (ARBOR_SCHEMA_REF, "arbor")


def test_an_arbor_iteration_becomes_one_experience_of_the_pinned_schema(tmp_path: Path) -> None:
    report = collect(MAPPING, arbor_raw_document(tmp_path), dry_run=True)

    assert (report.skipped, report.errors) == ((), ())
    [row] = report.collected
    experience = row.experience
    assert (row.unit_id, experience.schema_ref, experience.objective) == (
        UNIT_ID,
        ARBOR_SCHEMA_REF,
        "total_throughput_per_gpu@v1",
    )
    assert (experience.identity["gpu"], experience.outcome["decision"]) == ("mi355x", "KEEP")
    assert experience.change["patch"] == file_ref(tmp_path / "patch.diff")
    assert [ref.name for ref in experience.raw_logs] == ["bench_output.json", "patch.diff"]


def test_a_patch_keeps_a_line_the_configuration_rules_take_for_a_credential(tmp_path: Path) -> None:
    report = collect(MAPPING, arbor_raw_document(tmp_path, "+    eos_token = tokenizer.eos_token\n"), dry_run=True)

    assert [row.unit_id for row in report.collected] == [UNIT_ID]


def test_a_patch_that_holds_a_key_is_never_collected(tmp_path: Path) -> None:
    report = collect(MAPPING, arbor_raw_document(tmp_path, "+    api_key = 'sk-abcdefgh'\n"), dry_run=True)

    [skipped] = report.skipped
    assert report.collected == ()
    assert skipped.reason == "sensitive content in change.patch file patch.diff, line 1: api key"


def test_the_same_raw_document_always_becomes_the_same_experience(tmp_path: Path) -> None:
    document = arbor_raw_document(tmp_path)

    first, second = (collect(MAPPING, document, dry_run=True).collected for _ in range(2))

    assert [row.experience.to_dict() for row in first] == [row.experience.to_dict() for row in second]


def _service(home: Path, token: str, global_url: str | None = None) -> ExperienceHTTPService:
    """A service whose default schema is the packaged one, as a deployed service's is."""

    global_kb = (
        None if global_url is None else RemoteClient(RemoteConfig(global_url, GLOBAL_TOKEN, spool_root=home.parent))
    )
    return ExperienceHTTPService(
        HTTPServiceConfig(home, token),
        load_declaration(PACKAGED_DECLARATION),
        None,
        database=fresh_database(),
        global_kb=global_kb,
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


def _arbor_kb(url: str, token: str, tmp_path: Path) -> tuple[RemoteClient, RemoteExperienceKB]:
    client = RemoteClient(RemoteConfig(url, token, spool_root=tmp_path / "spool"))
    return client, RemoteExperienceKB(client, load_mapping(MAPPING).declaration)


def test_a_service_registers_arbor_s_schema_on_its_first_write_and_takes_a_record_once(tmp_path: Path) -> None:
    document = arbor_raw_document(tmp_path / "campaign")

    with _serving(_service(tmp_path / "local", LOCAL_TOKEN)) as url:
        client, kb = _arbor_kb(url, LOCAL_TOKEN, tmp_path)
        first = collect(MAPPING, document, kb=kb)
        again = collect(MAPPING, document, kb=kb)
        schemas = {schema["schema_ref"]: schema for schema in client.schemas()["schemas"]}
        missing = client.missing_files((file_ref(tmp_path / "campaign" / "patch.diff"),))

    assert [row.status for row in first.collected] == ["created"]
    assert [row.status for row in again.collected] == ["unchanged"]
    assert [producer["producer"] for producer in schemas[ARBOR_SCHEMA_REF]["producers"]] == ["arbor"]
    assert missing == ()


def test_arbor_s_records_reach_a_global_kb_and_another_workspace(tmp_path: Path) -> None:
    document = arbor_raw_document(tmp_path / "campaign")

    with _serving(_service(tmp_path / "global", GLOBAL_TOKEN)) as global_url:
        with _serving(_service(tmp_path / "local", LOCAL_TOKEN, global_url)) as local_url:
            local, kb = _arbor_kb(local_url, LOCAL_TOKEN, tmp_path)
            collect(MAPPING, document, kb=kb)
            pushed = local.push()
        with _serving(_service(tmp_path / "teammate", LOCAL_TOKEN, global_url)) as teammate_url:
            teammate, _ = _arbor_kb(teammate_url, LOCAL_TOKEN, tmp_path)
            pulled = teammate.pull(ARBOR_SCHEMA_REF)
            schemas = {schema["schema_ref"]: schema for schema in teammate.schemas()["schemas"]}

    assert (pushed["status"], pushed["created"]) == ("completed", 1)
    assert (pulled["status"], pulled["created"]) == ("completed", 1)
    assert schemas[ARBOR_SCHEMA_REF]["experiences"] == {"stored": 1, "visible": 1, "pulled": 1}
