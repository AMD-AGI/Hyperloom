# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The host contract: the records' schemas, their shapes, and a record held to its schema.

A part of ``arbor.interface`` (``arbor/interface.py``), which gives every name here back; import from there.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Iterator

from arbor.interface_parts.names import ROLE_SCHEMAS, ROLE_SCHEMA_DIR, SCHEMA_DIR, _SCHEMA_GLOB


#: A schema's words: what its shape leaves out.
SCHEMA_WORDS = ("title", "description", "$comment", "examples")
#: The keywords whose value maps names to schemas: a name there is a field's, never a keyword.
SCHEMA_NAMED = ("properties", "patternProperties", "$defs", "definitions")


def shape(node, named: bool = False):
    """A schema without its words: what a record may hold (its keys, their types and values, which are required),
    and not how the schema says it. ``SCHEMA_WORDS`` are dropped at every depth, except where the key is a field's
    name (under ``properties`` and the other ``SCHEMA_NAMED`` keywords)."""
    if isinstance(node, list):
        return [shape(v) for v in node]
    if not isinstance(node, dict):
        return node
    if named:
        return {k: shape(v) for k, v in node.items()}
    return {k: shape(v, k in SCHEMA_NAMED) for k, v in node.items() if k not in SCHEMA_WORDS}


def shape_digest(schema: dict) -> str:
    """The digest of a schema's shape: sha256 of its canonical JSON, as the fingerprint's."""
    return hashlib.sha256(json.dumps(shape(schema), sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]


def schemas() -> dict:
    """Every record schema's shape: the host's records' and the roles', by schema file."""
    files = sorted(
        [*SCHEMA_DIR.glob(_SCHEMA_GLOB), *ROLE_SCHEMA_DIR.glob(_SCHEMA_GLOB)], key=lambda p: (p.parent.name, p.name)
    )
    return {
        "what": "the digest of each record schema's shape: the schema without its words ("
        + ", ".join(f"`{w}`" for w in SCHEMA_WORDS)
        + "). It is part of the fingerprint: a change to what a record may hold "
        "takes a minor, and a schema's words may be put right without one",
        "shapes": {
            f"docs/schema/{p.parent.name}/{p.name}": shape_digest(json.loads(p.read_text(encoding="utf-8")))
            for p in files
        },
    }


# ── a JSON Schema subset, for the records ─────────────────────────────────────

_TYPES = {"object": dict, "array": list, "string": str, "boolean": bool, "null": type(None)}


def _is(value, kind: str) -> bool:
    if kind == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if kind == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    return isinstance(value, _TYPES[kind])


def _value_errors(doc, schema: dict, where: str) -> list[str]:
    """The lines for a value that is not the schema's ``const``, or not one of its ``enum``."""
    errors: list[str] = []
    if "const" in schema and doc != schema["const"]:
        errors.append(f"{where}: {doc!r}, not {schema['const']!r}")
    if "enum" in schema and doc not in schema["enum"]:
        errors.append(f"{where}: {doc!r} is not one of {schema['enum']}")
    return errors


def _object_parts(doc: dict, schema: dict, where: str) -> Iterator[str | tuple]:
    """An object against its schema, in the order its lines are said. A part is a line of the object's own (a
    required key it lacks, a key the schema does not take), or a value still to hold to a schema, as
    ``(value, schema, where)``. It holds no value itself: ``validate`` does, so the recursion is a frame a level."""
    props = schema.get("properties") or {}
    for key in schema.get("required") or []:
        if key not in doc:
            yield f"{where}: no `{key}`"
    extra = schema.get("additionalProperties", True)
    for key, value in doc.items():
        if key in props:
            yield value, props[key], f"{where}.{key}"
        elif extra is False:
            yield f"{where}: `{key}` is not in the schema"
        elif isinstance(extra, dict):
            yield value, extra, f"{where}.{key}"


def _array_parts(doc: list, schema: dict, where: str) -> Iterator[str | tuple]:
    """An array against its schema, in the same form: the line for too few items, then each item still to hold to
    the schema's ``items``."""
    if len(doc) < schema.get("minItems", 0):
        yield f"{where}: fewer than {schema['minItems']} items"
    if isinstance(schema.get("items"), dict):
        for i, item in enumerate(doc):
            yield item, schema["items"], f"{where}[{i}]"


def validate(doc, schema: dict, where: str = "$") -> list[str]:
    """What is wrong with ``doc`` against ``schema``: ``type``, ``enum``, ``const``, ``required``, ``properties``,
    ``additionalProperties`` (false or a schema), ``items`` and ``minItems``, the subset the host schemas use."""
    kinds = schema.get("type")
    if kinds is not None:
        kinds = [kinds] if isinstance(kinds, str) else kinds
        if not any(_is(doc, k) for k in kinds):
            return [f"{where}: {type(doc).__name__} where the schema takes {' or '.join(kinds)}"]
    errors = _value_errors(doc, schema, where)
    parts: Iterable[str | tuple] = ()
    if isinstance(doc, dict):
        parts = _object_parts(doc, schema, where)
    elif isinstance(doc, list):
        parts = _array_parts(doc, schema, where)
    for part in parts:
        errors += [part] if isinstance(part, str) else validate(*part)
    return errors


def schema(name: str) -> dict:
    """A record's schema: ``name`` one of ``SCHEMAS`` (what a host reads) or of ``ROLE_SCHEMAS`` (what crosses
    between the master and its workers)."""
    where = ROLE_SCHEMA_DIR if name in ROLE_SCHEMAS else SCHEMA_DIR
    return json.loads((where / f"{name}.schema.json").read_text())


def check_record(name: str, doc) -> list[str]:
    """What is wrong with a record ``doc`` (``name`` one of ``SCHEMAS`` or ``ROLE_SCHEMAS``)."""
    return validate(doc, schema(name))
