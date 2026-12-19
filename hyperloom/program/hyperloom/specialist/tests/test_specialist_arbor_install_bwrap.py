# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The adapter's install in a confined sandbox, under real bubblewrap: what pip installs for Arbor lands in the home's
site directory, out of the image's venv; Arbor's own commands import it through ``ARBOR_SITE``, and a server never
does. The sandbox, the image and the probe are the fixtures of the agent sandbox's bubblewrap tests."""

from __future__ import annotations

import json
import shlex
from pathlib import Path

import pytest

from hyperloom.common.isolation.bwrap import BwrapProbe
from hyperloom.specialist.arbor_adapter import ARBOR_PYTHON, INSTALL
from hyperloom.specialist.tests.test_specialist_agent_sandbox_bwrap import (  # noqa: F401  (fixtures)
    Image,
    _image_sandbox,
    area,
    image,
    probe,
)

pytestmark = pytest.mark.agent_isolation

#: What an inference server started in the sandbox sees: whether the SDK imports, which hl_shadow (the image's, or the
#: one the SDK's install brought), its import path and ``ARBOR_SITE``.
SERVER_SEES = r"""
import json, os, sys
try:
    import claude_agent_sdk
    sdk = "imported"
except ImportError:
    sdk = "absent"
import hl_shadow
print(json.dumps({"sdk": sdk, "shadow": hl_shadow.VALUE, "path": sys.path, "site": os.environ.get("ARBOR_SITE")}))
"""
#: An Arbor that reads ``ARBOR_SITE``: the directory on its own import path, at its import.
ARBOR_INIT = r"""
import os, sys
_site = os.environ.get("ARBOR_SITE")
if _site and _site not in sys.path:
    sys.path.insert(0, _site)
"""
#: Arbor's driver: imports the SDK, starts a server from its shell as its server turn does, says what each saw.
ARBOR_MAIN = r"""
import json, subprocess, sys
import claude_agent_sdk, hl_shadow
server = subprocess.run(["bash", "-c", "python3 server_sees.py"], capture_output=True, text=True)
if server.returncode:
    sys.exit(server.stderr)
print(json.dumps({"sdk": claude_agent_sdk.SHADOW, "shadow": hl_shadow.VALUE, "server": json.loads(server.stdout)}))
"""


def _arbor(agent: Path, init: str) -> Path:
    """An Arbor checkout in ``agent`` whose package's import runs ``init``."""
    checkout = agent / "arbor-checkout"
    for name, text in (("arbor/__init__.py", init), ("arbor/__main__.py", ARBOR_MAIN), ("server_sees.py", SERVER_SEES)):
        (checkout / name).parent.mkdir(parents=True, exist_ok=True)
        (checkout / name).write_text(text)
    return checkout


async def test_what_pip_installs_in_a_confined_sandbox_imports_for_arbor_alone_never_for_a_server(
    area: Path, probe: BwrapProbe, image: Image
) -> None:
    """Arbor's install puts the SDK, and every package its install brings, in the home's site directory, out of the
    image's venv; Arbor's commands, given it as ARBOR_SITE, import them; a server started from Arbor's shell, or from a
    plain shell of the sandbox, imports the image's packages, and its import path has no site directory."""
    sandbox = _image_sandbox(area, probe, image)
    checkout = _arbor(area / "agent", ARBOR_INIT)
    site = area / "agent" / "sandbox" / "home" / "site-packages"
    as_arbor = (
        'import os, sys; sys.path.insert(0, os.environ["ARBOR_SITE"]); '
        "import claude_agent_sdk; print(claude_agent_sdk.SHADOW)"
    )
    try:
        # INSTALL[0] is the Python 3.11 gate, not where the SDK goes.
        installed = [await sandbox.run(command, checkout, image.index(), 300) for command in INSTALL[1:]]
        driver = await sandbox.run(f"{ARBOR_PYTHON} -m arbor", checkout, {}, 120)
        simulated = await sandbox.run(f"{ARBOR_PYTHON} -c {shlex.quote(as_arbor)}", area, {}, 60)
        plain = await sandbox.run("python3 server_sees.py", checkout, {}, 60)
    finally:
        await sandbox.stop()

    assert [done.returncode for done in installed] == [0, 0, 0], [done.output for done in installed]
    packages = sorted(entry.name for entry in site.iterdir() if not entry.name.endswith(".dist-info"))
    assert packages == ["claude_agent_sdk", "hl_shadow", "yaml"]
    assert not list(image.venv.glob("lib/python*/site-packages/claude_agent_sdk")), "the install wrote the venv"
    assert driver.returncode == 0, driver.output
    seen = json.loads(driver.output.strip().splitlines()[-1])
    server = seen.pop("server")
    assert seen == {"sdk": "target", "shadow": "target"}, "Arbor imports the SDK and what its install brought"
    assert (simulated.returncode, simulated.output.strip()) == (0, "target"), simulated.output
    assert plain.returncode == 0, plain.output
    alone = json.loads(plain.output.strip().splitlines()[-1])
    for sees in (server, alone):
        assert (sees["sdk"], sees["shadow"]) == ("absent", "image"), sees
        assert not [entry for entry in sees["path"] if entry.startswith(str(site))], sees["path"]
    assert (server["site"], alone["site"]) == (str(site), None), "ARBOR_SITE is Arbor's commands' alone"


async def test_an_arbor_that_does_not_read_arbor_site_fails_its_install_saying_why(
    area: Path, probe: BwrapProbe, image: Image
) -> None:
    sandbox = _image_sandbox(area, probe, image)
    checkout = _arbor(area / "agent", "")
    site = area / "agent" / "sandbox" / "home" / "site-packages"
    try:
        installed = [await sandbox.run(command, checkout, image.index(), 300) for command in INSTALL[1:]]
    finally:
        await sandbox.stop()

    assert [done.returncode for done in installed] == [0, 0, 1], [done.output for done in installed]
    assert (site / "claude_agent_sdk").is_dir() and "No module named 'yaml'" in installed[-1].output
    said = (
        f"this Arbor does not read ARBOR_SITE, so it cannot import what pip installed in {site}:"
        " it needs Arbor v0.9.2.1 or later"
    )
    assert said in installed[-1].output, installed[-1].output
