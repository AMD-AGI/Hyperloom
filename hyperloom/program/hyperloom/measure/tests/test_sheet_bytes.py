# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What the sheet side writes for fixed inputs, byte for byte: a sheet, the form its fingerprint is taken over, the
sheet built for a call, an environment's document, the hash of a directory attachment, and a stack's identity."""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from hyperloom_common.gpu_card import GpuCard
from hyperloom.common.agentx_early_stop import EarlyStopMode
from hyperloom.common.gpu_power_settings import DeclaredPowerSettings
from hyperloom.contracts.measurement import AttachmentRef
from hyperloom.launch.server_pins import ServerPins
from hyperloom.measure.checkpoint import CheckpointPlan
from hyperloom.measure.compile import CompiledEnvironment, LocalBlobStore
from hyperloom.measure.declared_hardware import DeclaredHardware
from hyperloom.measure.hosted_spec import SpecContext, build_spec, dir_manifest_sha256
from hyperloom.measure.jit.native.needs import BuildNeed, BuildRef, EnvEntry, EnvRoot
from hyperloom.measure.socket import RoundPlan, SessionFacts, TestCall, TestMeta
from hyperloom.measure.spec import MeasurementSpec, canonical_for_fingerprint, fingerprint
from hyperloom.measure.stack_identity import StackIdentity
from hyperloom.measure.tests.bundle_factory import STAGING, base_launch, point_document, point_yaml, spec_document
from hyperloom.measure.tests.repro_fixtures import case_attachment

VERSION = "1.1.3+gtest"
CARD = GpuCard("AMD Instinct MI355X", "75a3", "gfx950", 256, 294912, 8000.0, 2400)
IMAGE = "sha256:" + "22" * 32
KEY, MANIFEST = "1" * 64, "2" * 64


def _canonical(document: Any) -> str:
    """The one JSON text a digest is taken over: sorted keys, no whitespace, non-ASCII as it is."""
    return json.dumps(document, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _full_document() -> dict[str, Any]:
    """A sheet that carries every optional part: a card, a declaration, two builds, pins, a checkpoint, a sweep."""
    document = copy.deepcopy(spec_document())
    document["kind"] = "accuracy"
    document["meta"] = {
        "purpose": "confirm",
        "priority": 0,
        "branch_id": "b2",
        "parent_commit": "beef",
        "retest_of": "r0",
    }
    document["hardware"].update(
        gpu_count=8,
        power_cap_w=1400,
        partition_mode="SPX",
        perf_level="auto",
        sclk_max_mhz=2400,
        npm="enabled",
        node_power_limit_w=9000,
        allow_shared_npm_node=True,
        card=dataclasses.asdict(CARD),
    )
    document["config"] = [point_document(point_yaml(conc=64)), point_document(point_yaml(conc=8))]
    document["attachments"].append(
        {"id": "case-1", "kind": "dir", "blob": "sha256:" + "66" * 32, "manifest_sha256": "77" * 32}
    )
    document["environment"]["roots"][0]["kind"] = "runtime"
    document["environment"]["roots"].append(
        {
            "id": "llamacpp",
            "kind": "executable",
            "import_name": "llamacpp",
            "dist": {"name": "llamacpp", "version": "f" * 40},
            "entries": [],
        }
    )
    document["environment"]["builds"] = [
        {"root_id": "sglang", "key": KEY, "manifest_sha256": MANIFEST},
        {"root_id": "llamacpp", "key": "3" * 64, "manifest_sha256": "4" * 64},
    ]
    document["procedure"].update(
        prep="conc_sweep",
        accuracy=True,
        rounds={"warmup": 0, "measure": 1},
        timeout_sec=7200,
        silence_timeout_sec=900.5,
        server_pins={"args": ["--max-num-seqs", "128"], "unset": ["--max-model-len"]},
        checkpoint={"reference_p50": 50, "mode": "enforce"},
        boot_budget_sec=5400,
    )
    document["outputs"]["max_total_bytes"] = 1024
    return document


def _plain_written() -> dict[str, Any]:
    """What a reader writes back of :func:`spec_document`: the card it read none of, and every time as a float."""
    written = copy.deepcopy(spec_document())
    written["hardware"]["card"] = None
    written["procedure"].update(timeout_sec=3600.0, silence_timeout_sec=600.0)
    return written


def _full_written() -> dict[str, Any]:
    """What a reader writes back of :func:`_full_document`: every power, time and checkpoint median as a float."""
    written = _full_document()
    written["hardware"].update(power_cap_w=1400.0, node_power_limit_w=9000.0)
    written["procedure"].update(timeout_sec=7200.0, boot_budget_sec=5400.0)
    written["procedure"]["checkpoint"]["reference_p50"] = 50.0
    return written


def test_the_bytes_of_a_sheet_are_its_document_as_canonical_json_with_its_numbers_as_the_reader_reads_them() -> None:
    for document, written in ((spec_document(), _plain_written()), (_full_document(), _full_written())):
        spec = MeasurementSpec.from_document(document)

        assert spec.to_bytes().decode() == _canonical(written)
        assert spec.sha256() == hashlib.sha256(_canonical(written).encode()).hexdigest()


def _fingerprinted(written: dict[str, Any], configs: list[dict[str, Any]]) -> dict[str, Any]:
    """The form a fingerprint is taken over, of the sheet written as ``written`` whose points load as ``configs``."""
    document = copy.deepcopy(written)
    del document["request_id"], document["meta"], document["procedure"]["deadline_unix"]
    del document["environment"]["blob_root"], document["tools"]["inference_suite"]["normalised"]
    document["procedure"]["base_launch"] = base_launch().digest()
    document["config"] = [{"yaml": config} for config in configs]
    return document


def _sweep_point(conc: int) -> dict[str, Any]:
    envs = {"CONC": str(conc), "NUM_PROMPTS": str(conc * 10), "RUN_EVAL": "false"}
    return {
        "benchmark": {"model": "m", "envs": envs},
        "server": {"pid_dir": "${PATH}", "port": 8000},
        "inferencex_path": "${PATH}",
    }


def test_a_fingerprint_is_taken_over_the_sheet_without_its_request_its_locations_and_its_normalised_manifest() -> None:
    grid = {"model": "m", "server": {"pid_dir": "${PATH}", "port": 8000}, "inferencex_path": "${PATH}"}
    cases = (
        (spec_document(), _fingerprinted(_plain_written(), [grid])),
        (_full_document(), _fingerprinted(_full_written(), [_sweep_point(64), _sweep_point(8)])),
    )
    for document, canonical in cases:
        spec = MeasurementSpec.from_document(document)
        digest = hashlib.sha256(_canonical(canonical).encode() + b"\n" + VERSION.encode()).hexdigest()

        assert _canonical(canonical_for_fingerprint(spec)) == _canonical(canonical)
        assert fingerprint(spec, hyperloom_version=VERSION) == digest[:16]


def test_a_path_valued_process_variable_is_a_placeholder_in_the_fingerprint() -> None:
    document = copy.deepcopy(spec_document())
    document["process_env"] = {"log_dir": "/shared/u1/logs", "AITER_LOG_LEVEL": "WARNING"}

    canonical = canonical_for_fingerprint(MeasurementSpec.from_document(document))

    assert canonical["process_env"] == {"log_dir": "${PATH}", "AITER_LOG_LEVEL": "WARNING"}


POINT = (
    "benchmark:\n  envs:\n    TP: '2'\n    CONC: '{conc}'\n    RUN_EVAL: 'false'\n    TABLE: ${{HL_ATTACH:k-table}}\n"
)


def _points(tmp_path: Path, *levels: int) -> tuple[Path, ...]:
    paths = []
    for index, level in enumerate(levels):
        path = tmp_path / f"point-{index}-c{level}.yaml"
        path.write_text(POINT.format(conc=level), encoding="utf-8")
        paths.append(path)
    return tuple(paths)


def _compiled(table: AttachmentRef) -> CompiledEnvironment:
    """An environment whose one package root names the ready build of its modules and that ships a table."""
    entries = (EnvEntry("ops/a.py", "upsert", "55" * 32, "0755"), EnvEntry("ops/old.py", "delete"))
    return CompiledEnvironment(
        recipe=None,  # type: ignore[arg-type]
        base_image_digest=IMAGE,
        roots=(EnvRoot("aiter", "aiter", "amd-aiter", "0.1.9", entries),),
        attachments=(table,),
        envs={},
        blob_root=Path("/session/blobs"),
        builds=(BuildNeed("aiter", SimpleNamespace(key=KEY)),),  # type: ignore[arg-type]
        build_refs=(BuildRef("aiter", KEY, MANIFEST),),
    )


ENVIRONMENT_DOCUMENT = {
    "roots": [
        {
            "id": "aiter",
            "kind": "package",
            "import_name": "aiter",
            "dist": {"name": "amd-aiter", "version": "0.1.9"},
            "entries": [
                {"path": "ops/a.py", "op": "upsert", "blob": "sha256:" + "55" * 32, "mode": "0755"},
                {"path": "ops/old.py", "op": "delete"},
            ],
        }
    ],
    "runtime": None,
    "blob_root": "/session/blobs",
    "builds": [{"root_id": "aiter", "key": KEY, "manifest_sha256": MANIFEST}],
}


def test_a_compiled_environment_is_written_as_the_sheet_s_environment_section() -> None:
    environment = _compiled(AttachmentRef("k-table", "file", "0" * 64))

    assert environment.to_document() == ENVIRONMENT_DOCUMENT
    assert "builds" not in dataclasses.replace(environment, builds=(), build_refs=()).to_document()


def _tools() -> dict[str, Any]:
    return {
        "inference_suite": {"staging": STAGING.sha256(), "normalised": STAGING.to_document()},
        "inferencex": {"commit": base_launch().client.commit},
    }


def test_the_sheet_built_for_a_call_says_everything_the_call_and_its_context_say(tmp_path: Path) -> None:
    blobs = LocalBlobStore(tmp_path / "blobs")
    table = AttachmentRef("k-table", "file", blobs.put(b"table"))
    case = case_attachment(blobs, "exit 0\n")
    points = _points(tmp_path, 4, 8)
    call = TestCall(
        points=points,
        output_dir=tmp_path / "out",
        timeout_sec=90,
        cwd=str(tmp_path),
        task_id="req-1",
        kind="repro",
        prep="conc_sweep",
        rounds=RoundPlan(warmup_rounds=None),
        meta=TestMeta(purpose="confirm", priority=1, branch_id="b7", parent_commit="abc123", retest_of="req-0"),
        silence_timeout_sec=30,
        unset_envs=("PYTHONPATH", "LD_PRELOAD", "PYTHONPATH"),
        env_overrides={"AITER_LOG_LEVEL": "DEBUG"},
        environment=_compiled(table),
        session_facts=SessionFacts(
            staging=STAGING, base_launch=base_launch(), server_pins=ServerPins(("--max-num-seqs", "128"), ())
        ),
        attachments=(case,),
        checkpoint=CheckpointPlan(50.0, EarlyStopMode.SHADOW),
        boot_budget_sec=5400,
    )
    ctx = SpecContext(
        image_ref=f"registry.invalid/fw@{IMAGE}",
        image_digest=IMAGE,
        gpu_type="MI355X",
        blobs=blobs,
        card=CARD,
        max_total_bytes=2048,
        platform_env={"NCCL_IB_SL": "3", "HOME": "/h", "HSA_ENABLE_SDMA": "0"},
        process_environ={"HYPERLOOM_PERF_NOISE_PCT": "2", "HOME": "/h", "HYPERLOOM_AGENTIC_BACKEND": "x"},
        blob_root="/unused/beside/a/compiled/environment",
        declared=DeclaredHardware(DeclaredPowerSettings(power_cap_w=1000.0, perf_level="auto"), partition_mode="CPX"),
    )

    sheet = build_spec(call, request_id="req-1", ctx=ctx, deadline_unix=1234.5)

    script = hashlib.sha256(b"exit 0\n").hexdigest()
    expected = {
        "schema": "hyperloom.measurement-spec/v2",
        "request_id": "req-1",
        "kind": "repro",
        "meta": {
            "purpose": "confirm",
            "priority": 1,
            "branch_id": "b7",
            "parent_commit": "abc123",
            "retest_of": "req-0",
        },
        "hardware": {
            "gpu_type": "MI355X",
            "gpu_count": 2,
            "power_cap_w": 1000.0,
            "partition_mode": "CPX",
            "perf_level": "auto",
            "card": dataclasses.asdict(CARD),
        },
        "image": {"ref": f"registry.invalid/fw@{IMAGE}", "digest": IMAGE},
        "config": [point_document(path.read_text(encoding="utf-8")) for path in points],
        "attachments": [
            {"id": "k-table", "kind": "file", "blob": f"sha256:{table.sha256}", "manifest_sha256": table.sha256},
            {
                "id": "case-1",
                "kind": "dir",
                "blob": f"sha256:{case.sha256}",
                "manifest_sha256": dir_manifest_sha256([("repro.sh", 7, script)]),
            },
        ],
        "process_env": {
            "HYPERLOOM_AGENTIC_BACKEND": "x",
            "HYPERLOOM_PERF_NOISE_PCT": "2",
            "AITER_LOG_LEVEL": "DEBUG",
        },
        "platform_env": {"HSA_ENABLE_SDMA": "0", "NCCL_IB_SL": "3"},
        "unset_envs": ["PYTHONPATH", "LD_PRELOAD"],
        "tools": _tools(),
        "environment": ENVIRONMENT_DOCUMENT,
        "model_hashes": {},
        "procedure": {
            "prep": "conc_sweep",
            "rounds": {"warmup": 1, "measure": 1},
            "accuracy": False,
            "timeout_sec": 90.0,
            "silence_timeout_sec": 30.0,
            "deadline_unix": 1234.5,
            "base_launch": base_launch().to_document(),
            "server_pins": {"args": ["--max-num-seqs", "128"], "unset": []},
            "checkpoint": {"reference_p50": 50.0, "mode": "shadow"},
            "boot_budget_sec": 5400.0,
        },
        "outputs": {"result_dir": "results", "max_total_bytes": 2048},
    }
    assert sheet.to_bytes().decode() == _canonical(expected)


def test_the_sheet_built_for_a_call_that_says_the_least_fills_in_what_a_sheet_must_say(tmp_path: Path) -> None:
    blobs = LocalBlobStore(tmp_path / "blobs")
    table = AttachmentRef("k-table", "file", blobs.put(b"table"))
    points = _points(tmp_path, 4)
    call = TestCall(
        points=points,
        output_dir=tmp_path / "out",
        timeout_sec=60,
        cwd=str(tmp_path),
        task_id="req-2",
        session_facts=SessionFacts(staging=STAGING, base_launch=base_launch()),
        attachments=(table,),
    )
    ctx = SpecContext(
        image_ref=f"registry.invalid/fw@{IMAGE}",
        image_digest=IMAGE,
        gpu_type="FakeGPU",
        blobs=blobs,
        platform_env={},
        process_environ={},
    )

    sheet = build_spec(call, request_id="req-2", ctx=ctx, deadline_unix=7)

    expected = {
        "schema": "hyperloom.measurement-spec/v2",
        "request_id": "req-2",
        "kind": "test",
        "meta": {
            "purpose": "explore",
            "priority": None,
            "branch_id": "none",
            "parent_commit": "none",
            "retest_of": None,
        },
        "hardware": {"gpu_type": "FakeGPU", "gpu_count": 2, "power_cap_w": None, "partition_mode": None, "card": None},
        "image": {"ref": f"registry.invalid/fw@{IMAGE}", "digest": IMAGE},
        "config": [point_document(points[0].read_text(encoding="utf-8"))],
        "attachments": [
            {"id": "k-table", "kind": "file", "blob": f"sha256:{table.sha256}", "manifest_sha256": table.sha256}
        ],
        "process_env": {},
        "platform_env": {},
        "unset_envs": [],
        "tools": _tools(),
        "environment": {"roots": [], "runtime": None, "blob_root": "/"},
        "model_hashes": {},
        "procedure": {
            "prep": "grid",
            "rounds": {"warmup": 1, "measure": 1},
            "accuracy": False,
            "timeout_sec": 60.0,
            "silence_timeout_sec": 60.0,
            "deadline_unix": 7.0,
            "base_launch": base_launch().to_document(),
        },
        "outputs": {"result_dir": "results", "max_total_bytes": 4 * 1024**3},
    }
    assert sheet.to_bytes().decode() == _canonical(expected)


def test_the_hash_of_a_directory_attachment_is_taken_over_its_sorted_files() -> None:
    entries = [("b/x.py", 3, "aa" * 32), ("a.sh", 7, "bb" * 32)]

    assert dir_manifest_sha256(entries) == "2d983f067460471e17d24f8507dda320c7ee67ea84f1aa4bfef74948c03c000b"
    assert dir_manifest_sha256(entries[::-1]) == dir_manifest_sha256(entries)


def test_a_stack_is_named_by_the_digest_of_its_facts_and_by_its_framework_and_version() -> None:
    facts = {"python": "3.12.3", "rocm": "6.4.1-120", "vllm.version": "1.0", "vllm.record": "ab" * 32}

    stack = StackIdentity("vllm", "1.0", facts)

    assert stack.digest == "sha256:2236348e814425878bcd66dc079b78234d9cb4b39bb317f90422d9fccfa05989"
    assert stack.ref == "hyperloom-stack/vllm-1.0"
