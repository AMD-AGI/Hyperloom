# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The contract's fingerprint covers what each record's schema allows (arbor.host 2.71)."""

import json
import shutil
from pathlib import Path

from arbor import interface
from arbor.interface_parts import validation as schemas_part


def test_a_shape_is_the_schema_without_its_words():
    schema = {
        "title": "t",
        "description": "d",
        "type": "object",
        "required": ["a"],
        "properties": {
            "a": {"type": "string", "description": "says"},
            "description": {"type": "string", "title": "a field of that name"},
            "b": {"type": "array", "items": {"enum": ["x", "y"], "$comment": "c"}, "examples": [[]]},
        },
    }
    assert interface.shape(schema) == {
        "type": "object",
        "required": ["a"],
        "properties": {
            "a": {"type": "string"},
            "description": {"type": "string"},
            "b": {"type": "array", "items": {"enum": ["x", "y"]}},
        },
    }


def test_every_schema_file_has_its_shape_in_the_contract():
    shapes = interface.contract()["schemas"]["shapes"]
    on_disk = {
        f"docs/schema/{p.parent.name}/{p.name}"
        for d in (interface.SCHEMA_DIR, interface.ROLE_SCHEMA_DIR)
        for p in d.glob("*.schema.json")
    }
    assert set(shapes) == on_disk and len(on_disk) == len(interface.SCHEMAS) + len(interface.ROLE_SCHEMAS)
    for name in (*interface.SCHEMAS, *interface.ROLE_SCHEMAS):
        where = "roles" if name in interface.ROLE_SCHEMAS else "host"
        assert shapes[f"docs/schema/{where}/{name}.schema.json"] == interface.shape_digest(interface.schema(name))


def _copy(monkeypatch, tmp_path: Path) -> Path:
    for attr in ("SCHEMA_DIR", "ROLE_SCHEMA_DIR"):
        src = getattr(interface, attr)
        dst = tmp_path / "docs" / "schema" / src.name
        shutil.copytree(src, dst)
        # The folders are read in two modules: the vocabulary reads them where it is, in the file; a schema and
        # the schemas' shapes are read in the part that holds them. A stand-in is set where its reader is.
        monkeypatch.setattr(interface, attr, dst)
        monkeypatch.setattr(schemas_part, attr, dst)
    return tmp_path / "docs" / "schema"


def test_a_schema_s_words_change_without_a_number_and_its_shape_does_not(monkeypatch, tmp_path: Path):
    before = interface.fingerprint()
    root = _copy(monkeypatch, tmp_path)
    assert interface.fingerprint() == before, "a copy of the schemas is the same contract"
    for rel in ("host/exit.schema.json", "roles/work_order.schema.json"):
        path = root / rel
        text = path.read_text(encoding="utf-8")
        doc = json.loads(text)
        doc["description"] = doc.get("description", "") + " Said better."
        first = next(iter(doc["properties"]))
        doc["properties"][first]["description"] = "said better too"
        path.write_text(json.dumps(doc), encoding="utf-8")
        assert interface.fingerprint() == before, f"{rel}: words alone moved the fingerprint"
        doc["properties"]["a_new_field"] = {"type": "string"}
        path.write_text(json.dumps(doc), encoding="utf-8")
        assert interface.fingerprint() != before, f"{rel}: a new field did not move the fingerprint"
        path.write_text(text, encoding="utf-8")
    assert interface.fingerprint() == before


def test_a_new_schema_file_moves_the_fingerprint(monkeypatch, tmp_path: Path):
    before = interface.fingerprint()
    root = _copy(monkeypatch, tmp_path)
    (root / "roles" / "another.schema.json").write_text(json.dumps({"type": "object"}), encoding="utf-8")
    assert interface.fingerprint() != before
