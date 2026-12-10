# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The environment an enabled combo was measured in, as its handover records it, and the check of it.

``environment.json`` names what the run installed, each distribution those installs changed with the version they
left, and the facts of the software stack afterwards (:func:`~hyperloom.measure.stack_identity.stack_identity`), which
a session whose launcher names no image is identified by. An environment that was rebuilt, on a restarted container
or another host of the image, is the recorded one when it shows the same versions and the same facts:
``python -m hyperloom_multibranch.enablement.environment <environment.json>`` prints each difference and exits 1 when
there is one, 2 when the record or the stack cannot be read.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from hyperloom.measure.stack_identity import StackProbeError, stack_identity
from hyperloom_common.jsonio import read_json_strict

ENVIRONMENT_FILE = "environment.json"
ENVIRONMENT_SCHEMA = "hyperloom-enablement-environment/1"
EXIT_DIFFERENT, EXIT_UNREADABLE = 1, 2


@dataclass(frozen=True)
class EnvironmentRecord:
    """The environment of ``framework`` under ``interpreter`` after an enablement: ``installs`` are the installs it
    made, each with its request and what the request resolved to; ``distributions`` the version of each distribution
    they changed; ``stack`` the stack's facts, empty when a launcher named the image the combo was measured on."""

    framework: str
    interpreter: str
    installs: tuple[Mapping[str, object], ...] = ()
    distributions: Mapping[str, str] = field(default_factory=dict)
    stack: Mapping[str, str] = field(default_factory=dict)

    def to_document(self) -> dict[str, object]:
        return {
            "schema": ENVIRONMENT_SCHEMA,
            "framework": self.framework,
            "interpreter": self.interpreter,
            "installs": [dict(install) for install in self.installs],
            "distributions": dict(self.distributions),
            "stack": dict(self.stack),
        }

    @classmethod
    def from_document(cls, document: Mapping[str, object]) -> EnvironmentRecord:
        """Raises ``ValueError`` for a document that is not a record of :data:`ENVIRONMENT_SCHEMA`."""
        distributions, stack = document.get("distributions"), document.get("stack")
        framework, installs = document.get("framework"), document.get("installs")
        if document.get("schema") != ENVIRONMENT_SCHEMA or not isinstance(framework, str):
            raise ValueError(f"not a {ENVIRONMENT_SCHEMA} record")
        if not isinstance(distributions, Mapping) or not isinstance(stack, Mapping) or not isinstance(installs, list):
            raise ValueError("the record names its installs as a list, its distributions and its stack as objects")
        return cls(
            framework,
            str(document.get("interpreter") or ""),
            tuple(dict(install) for install in installs),
            {str(name): str(version) for name, version in distributions.items()},
            {str(name): str(value) for name, value in stack.items()},
        )


def installed_version(name: str) -> str | None:
    """The version of the distribution ``name`` this interpreter holds, ``None`` when it holds none."""
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def differences(record: EnvironmentRecord) -> list[str]:
    """What this interpreter's environment shows that ``record`` does not, one line each. Blocks.

    Raises:
        StackProbeError: The record names stack facts, and this machine's stack cannot be probed.
    """
    found = []
    for name, version in sorted(record.distributions.items()):
        installed = installed_version(name) or "not installed"
        if installed != version:
            found.append(f"{name} is {installed}, recorded as {version}")
    if record.stack:
        now = stack_identity(record.framework).facts
        for fact in sorted(record.stack.keys() | now.keys()):
            if record.stack.get(fact) != now.get(fact):
                found.append(f"stack fact {fact} is {now.get(fact)!r}, recorded as {record.stack.get(fact)!r}")
    return found


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check this environment against an enablement's environment.json.")
    parser.add_argument("record", type=Path, help="the environment.json of an enablement handover")
    record_path = parser.parse_args(argv).record
    try:
        record = EnvironmentRecord.from_document(read_json_strict(record_path, require_dict=True))
        found = differences(record)
    except (OSError, ValueError, StackProbeError) as exc:
        print(f"the environment cannot be checked against {record_path}: {exc}", file=sys.stderr)
        return EXIT_UNREADABLE
    for line in found:
        print(line, file=sys.stderr)
    if found:
        print(f"this environment is not the one {record_path} records", file=sys.stderr)
        return EXIT_DIFFERENT
    print(f"this environment is the one {record_path} records")
    return 0


__all__ = ["ENVIRONMENT_FILE", "ENVIRONMENT_SCHEMA", "EnvironmentRecord", "differences", "installed_version", "main"]


if __name__ == "__main__":
    sys.exit(main())
