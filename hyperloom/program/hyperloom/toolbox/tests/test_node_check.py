# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What a session asks of another node before it places a branch there: the facts read on the node, and where they are
not the session's own. The node is this host behind a launch line that starts from an empty environment."""

import errno
import json
import os
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from hyperloom_common.checkout import import_roots
from hyperloom_common.gpu_card import GpuCard
from hyperloom.common.gpu_power_settings import DeclaredPowerSettings
from hyperloom.common.image_names import IMAGE_DIGEST_VAR, IMAGE_REF_VAR
from hyperloom.measure.declared_hardware import DeclaredHardware
from hyperloom.measure.pins import ActiveImage, ImagePinError, PinnedImage
from hyperloom.measure.runner.hardware import SettingsCheck
from hyperloom.measure.stack_identity import StackIdentity
from hyperloom.measure.user_tree import USER_TREE_ENV
from hyperloom.sandbox.card_occupancy import CardReading, Holder
from hyperloom.sandbox.launch_line import LaunchLineSandbox
from hyperloom.sandbox.node import node_name
from hyperloom.sandbox.tests.kernel_tree import KernelTree
from hyperloom.toolbox import node_check
from hyperloom.toolbox.node_check import (
    PROVE_SECONDS,
    NodeRequest,
    facts,
    main,
    needs,
    private_to,
    problems,
    prove_node,
)

DIGEST = "sha256:" + "a" * 64
OTHER = "sha256:" + "b" * 64
CARD = GpuCard("AMD Instinct MI300X", "74a1", "gfx942", 304, 196608, 5300.0, 2100)
LINE = ("env", "-i", f"PATH={os.environ['PATH']}")


def _request(tmp_path: Path, **kw) -> NodeRequest:
    directory = tmp_path / "session"
    directory.mkdir(mode=0o700, exist_ok=True)
    values = {
        "node": "node-b",
        "cards": (2, 3),
        "framework": "vllm",
        "directory": str(directory),
        "probe": str(directory / "node-b.probe"),
    }
    return NodeRequest(**{**values, **kw})


def _answer(**kw) -> dict:
    """A node's facts with nothing wrong, for a session of account 1000 on :data:`DIGEST` whose probe reads ``p``."""
    good = {
        "node": "node-b",
        "uid": 1000,
        "image": {"digest": DIGEST},
        "directory": {"private": True},
        "probe": {"text": "p"},
        "cards": {"holders": []},
        "kinds": {"cards": {}},
        "settings": {"problems": []},
        "reads": {},
        "runs": {},
        "unset": [],
        "clock": [time.time(), time.time()],
    }
    return {**good, **kw}


def _problems(request: NodeRequest, answer: dict) -> list[str]:
    return problems(request, answer, uid=1000, image_digest=DIGEST, probe="p")


def test_a_request_crosses_to_the_node_as_json_with_what_the_session_declares(tmp_path):
    declared = DeclaredHardware(DeclaredPowerSettings(power_cap_w=600.0, perf_level="auto"), "SPX", True)
    asked = {"reads": (("the model", "/models/m"),), "credentials": ("HF_TOKEN",)}
    asked["runs"] = (("the session's python3", "/venv/bin/python3"),)
    asked["kind"] = CARD
    request = _request(tmp_path, declared=declared, **asked)

    assert NodeRequest.from_json(request.to_json()) == request
    assert NodeRequest.from_json(_request(tmp_path).to_json()) == _request(tmp_path)


def test_a_node_that_is_as_the_session_has_no_problem(tmp_path):
    assert _problems(_request(tmp_path), _answer()) == []


@pytest.mark.parametrize(
    ("fact", "said"),
    [
        ({"node": "node-z"}, "it answers to the name node-z"),
        ({"uid": 0}, "its commands run as account 0, the session as 1000"),
        ({"image": {"digest": OTHER}}, f"its image is {OTHER}, the session's {DIGEST}"),
        ({"image": {"unread": "no stack"}}, "its image cannot be told: no stack"),
        ({"directory": {"unread": "no directory"}}, "it does not see the session's directory"),
        ({"probe": {"text": "another"}}, "is another directory there: the file the session wrote reads otherwise"),
        ({"probe": {"unread": "No such file"}}, "is another directory there: No such file"),
        ({"directory": {"private": False}}, "another account can reach"),
        ({"cards": {"unread": "permission denied"}}, "who holds its cards cannot be read: permission denied"),
        (
            {"cards": {"holders": [{"card": 3, "pid": 77, "command": "vllm serve"}]}},
            "its card 3 is held by process 77 (vllm serve)",
        ),
        (
            {"settings": {"problems": ["GPU 2 power cap reads 750, declared 600"]}},
            "its cards are not as the session declares: GPU 2 power cap reads 750, declared 600",
        ),
    ],
)
def test_each_fact_that_is_not_the_sessions_is_said(tmp_path, fact, said):
    found = _problems(_request(tmp_path), _answer(**fact))

    assert len(found) == 1 and said in found[0]


def test_every_problem_of_a_node_is_said_not_only_the_first(tmp_path):
    answer = _answer(node="node-z", uid=0, cards={"holders": [{"card": 2, "pid": 5, "command": ""}]})

    assert _problems(_request(tmp_path), answer) == [
        "it answers to the name node-z",
        "its commands run as account 0, the session as 1000",
        "its card 2 is held by process 5",
    ]


def test_a_directory_is_private_when_it_or_one_above_it_is_its_accounts_alone(tmp_path):
    """What lies below a directory nobody else can enter is nobody else's to reach, whatever its own mode says."""
    mine = tmp_path / "mine"
    mine.mkdir(mode=0o700)
    below = mine / "open"
    below.mkdir()
    below.chmod(0o777)

    assert private_to(mine, os.getuid()) and private_to(below, os.getuid())
    assert not private_to(below, os.getuid() + 1), "another account's own directory is not this one's"
    assert not private_to(Path("/"), os.getuid()) and not private_to(tmp_path / "absent", os.getuid())


def _readers(monkeypatch, *, image=DIGEST, reading=CardReading(), check=SettingsCheck(), machine=(CARD,) * 4) -> dict:
    """Stand in for what reads the image, the machine's cards, their holders and their settings; what each was asked is
    returned."""
    asked: dict = {}

    def pin(framework, environ):
        asked["framework"] = framework
        if isinstance(image, Exception):
            raise image
        return PinnedImage(ActiveImage("image", image), None)

    def holders(cards):
        asked["cards"] = tuple(cards)
        return reading

    def settings(declared, environ):
        asked["declared"], asked["mask"] = declared, dict(environ)
        return check

    monkeypatch.setattr("hyperloom.toolbox.node_check.pin_session_image", pin)
    monkeypatch.setattr("hyperloom.toolbox.node_check.read_cards", lambda: list(machine))
    monkeypatch.setattr("hyperloom.sandbox.card_occupancy.read_settled_holders", holders)
    monkeypatch.setattr("hyperloom.measure.runner.hardware.check_settings", settings)
    monkeypatch.setenv("NODE_NAME", "node-b")
    return asked


def test_the_facts_are_read_of_this_machine_for_the_cards_and_the_directory_asked(tmp_path, monkeypatch):
    request = _request(tmp_path, declared=DeclaredHardware(DeclaredPowerSettings(power_cap_w=600.0)))
    Path(request.probe).write_text("p")
    asked = _readers(monkeypatch)

    read = facts(request)

    assert read == {
        "node": "node-b",
        "uid": os.getuid(),
        "image": {"digest": DIGEST, "source": "declared"},
        "directory": {"private": True},
        "probe": {"text": "p"},
        "cards": {"holders": []},
        "kinds": {"cards": {"2": asdict(CARD), "3": asdict(CARD)}},
        "settings": {"problems": []},
        "reads": {},
        "runs": {},
        "unset": [],
        "clock": read["clock"],
    }
    assert asked == {
        "framework": "vllm",
        "cards": (2, 3),
        "declared": request.declared,
        "mask": {"ROCR_VISIBLE_DEVICES": "2,3"},
    }
    assert problems(request, read, uid=os.getuid(), image_digest=DIGEST, probe="p") == []


def test_a_reading_that_fails_says_why_and_hides_no_other(tmp_path, monkeypatch):
    request = _request(tmp_path)
    reading = CardReading(holders=(Holder(3, 77, "vllm serve"),))
    check = SettingsCheck(problems=("GPU 2 power cap reads 750, declared 600",))
    _readers(monkeypatch, image=ImagePinError("no stack"), reading=reading, check=check)

    read = facts(request)

    assert read["image"] == {"unread": "no stack"}
    assert read["directory"] == {"private": True} and "unread" in read["probe"]
    assert read["cards"] == {"holders": [{"card": 3, "pid": 77, "command": "vllm serve"}]}
    assert read["settings"] == {"problems": ["GPU 2 power cap reads 750, declared 600"]}
    assert facts(_request(tmp_path, directory=str(tmp_path / "absent")))["directory"] == {"unread": "no directory"}


def test_a_card_of_another_kind_than_the_session_s_is_said_and_so_are_cards_nothing_describes(tmp_path, monkeypatch):
    """Power settings that agree say nothing of the card: a node of another generation passed for one of the session's."""
    other = GpuCard("AMD Instinct MI355X", "75a3", "gfx950", 256, 294912, 8000.0, 2400)
    request = _request(tmp_path, kind=CARD)
    _readers(monkeypatch, machine=(CARD, CARD, CARD, other))
    now = time.time()

    assert needs(request, facts(request), now, now + 60) == [
        f"its card 3 is {other.describe()}, the session's {CARD.describe()}"
    ]
    _readers(monkeypatch, machine=(CARD, CARD, CARD))
    assert needs(request, facts(request), now, now + 60) == [
        "its cards cannot be described: the machine has 3 and no card 3"
    ]
    assert needs(replace(request, kind=None), facts(request), now, now + 60) == [], (
        "a session that read no card asks none"
    )


def test_a_place_the_node_s_account_cannot_look_at_is_said_and_hides_no_other_reading(tmp_path, monkeypatch):
    """A node that runs as another account cannot enter a directory that is the session's account's alone. What is
    wrong there is the account, which only an answer can say."""
    closed = tmp_path / "closed"
    request = _request(
        tmp_path,
        directory=str(closed / "session"),
        probe=str(closed / "session" / "node-b.probe"),
        reads=(("the model", str(closed / "model")),),
        runs=(("the agent's CLI", str(closed / "claude")),),
    )
    looked_at, denied = Path.stat, os.strerror(errno.EACCES)

    def refused(path: Path, **kw):
        if closed in path.parents:
            raise PermissionError(errno.EACCES, denied, str(path))
        return looked_at(path, **kw)

    _readers(monkeypatch)
    monkeypatch.setattr(Path, "stat", refused)  # a stand-in for the mode, which does not keep root out

    read = facts(request)

    assert read["directory"] == {"unread": denied}
    assert [*read["reads"].values(), *read["runs"].values()] == [f"cannot be looked at there ({denied})"] * 2
    assert problems(request, {**read, "uid": 0}, uid=1000, image_digest=DIGEST, probe="p") == [
        "its commands run as account 0, the session as 1000",
        f"it does not see the session's directory {request.directory}: {denied}",
    ]


def test_cards_whose_holders_cannot_be_read_are_said_so(tmp_path, monkeypatch):
    _readers(monkeypatch, reading=CardReading(unavailable="the kernel lists no GPU"))

    assert facts(_request(tmp_path))["cards"] == {"unread": "the kernel lists no GPU"}


def test_a_process_that_ended_a_moment_before_holds_no_card_and_one_that_stays_does(tmp_path, monkeypatch):
    """In a pid namespace of its own a node's container lists what an earlier run's server held until the driver has
    freed it. A node is proved once, when the session starts, so it would stay out until the next start."""
    tree = KernelTree(tmp_path / "kernel", pid_namespace="pid:[4026532001]")
    monkeypatch.setattr("hyperloom.common.kfd_topology.KFD_PATH", tree.kfd)
    monkeypatch.setattr("hyperloom.sandbox.card_occupancy.PROC_PATH", tree.procfs)
    clock = SimpleNamespace(now=0.0)
    freed = {2: 3.0, 3: float("inf")}

    def sleep(seconds: float) -> None:
        clock.now += seconds
        for card, at in freed.items():
            if clock.now >= at:
                tree.holds(3000 + card, card, vram=0, queues=0)

    monkeypatch.setattr(
        "hyperloom.sandbox.card_occupancy.time", SimpleNamespace(monotonic=lambda: clock.now, sleep=sleep)
    )
    for card in freed:
        tree.holds(3000 + card, card, vram=8 << 30, queues=0)

    assert node_check._holders([2]) == {"holders": []} and clock.now == 3.0
    assert [holder["card"] for holder in node_check._holders([2, 3])["holders"]] == [3]
    assert clock.now < PROVE_SECONDS / 2


def test_the_command_prints_the_facts_of_its_request(tmp_path, monkeypatch, capsys):
    request = _request(tmp_path)
    _readers(monkeypatch)

    assert main([request.to_json()]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed == {**facts(request), "clock": printed["clock"]}
    assert main([]) == 2 and "usage" in capsys.readouterr().err


def _interpreter(tmp_path: Path, request: NodeRequest, body: str) -> str:
    """A stand-in for the session's interpreter on the node: it is given the module and the request, as the real one
    is, and runs ``body`` with ``$probe`` set to what the request's probe file reads there."""
    script, asked = tmp_path / "python", tmp_path / "request.json"
    asked.write_text(request.to_json())
    script.write_text(
        "#!/bin/bash\n"
        f'[ "$1 $2" = "-m hyperloom.toolbox.node_check" ] && [ "$3" = "$(cat {asked})" ] || exit 64\n'
        f"probe=$(cat {request.probe})\n{body}\n"
    )
    script.chmod(0o755)
    return str(script)


def _proof(monkeypatch, request: NodeRequest, body: str, *, line=LINE, digest: str = DIGEST) -> list[str]:
    """What the proof finds of a node whose interpreter at the session's own path is a stand-in that runs ``body``."""
    monkeypatch.setattr(sys, "executable", _interpreter(Path(request.directory).parent, request, body))
    return prove_node(LaunchLineSandbox("node-b", line), request, digest)


def _good(request: NodeRequest) -> str:
    answer = _answer(uid=os.getuid())
    return f"cat <<EOF\n{json.dumps({**answer, 'probe': {'text': 'PROBE'}}).replace('PROBE', '$probe')}\nEOF"


def test_a_node_is_proved_by_one_command_in_its_container_that_reads_the_sessions_probe(tmp_path, monkeypatch):
    request = _request(tmp_path)

    found = _proof(monkeypatch, request, _good(request))

    assert found == [] and len(Path(request.probe).read_text()) == 32


def test_a_node_with_another_image_is_refused_with_both_digests(tmp_path, monkeypatch):
    request = _request(tmp_path)

    found = _proof(monkeypatch, request, _good(request), digest=OTHER)

    assert found == [f"its image is {DIGEST}, the session's {OTHER}"]


def test_a_node_that_is_not_reached_or_cannot_run_the_check_is_refused_with_why(tmp_path, monkeypatch):
    request = _request(tmp_path)
    node = LaunchLineSandbox("node-b", LINE)
    unreached = LaunchLineSandbox("node-b", ("bash", "-c", "echo 'no route to host' >&2; exit 255", "line"))
    absent = str(tmp_path / "no-such-python")

    assert "it was not reached" in prove_node(unreached, request, DIGEST)[0]
    assert _proof(monkeypatch, request, "echo 'No module named hyperloom' >&2; exit 1") == [
        f"the check did not run there with {sys.executable} (exit 1): No module named hyperloom"
    ]
    assert "its answer cannot be read" in _proof(monkeypatch, request, "echo not json")[0]
    assert "its answer cannot be read" in _proof(monkeypatch, request, "echo '{}'")[0]
    monkeypatch.setattr(sys, "executable", absent)
    assert f"the check did not run there with {absent} (exit 127)" in prove_node(node, request, DIGEST)[0]


NOT_HELD = "its value is not sent to a node, so whoever starts the node's container gives it"


def test_what_a_branch_reads_and_holds_is_read_on_the_node_and_a_credential_by_its_name_alone(tmp_path, monkeypatch):
    model, absent = tmp_path / "model", tmp_path / "absent"
    model.mkdir()
    _readers(monkeypatch)
    monkeypatch.setenv("HF_TOKEN", "a-value")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    reads = (("the model", str(model)), ("the staged tools of the bench", str(absent)))
    request = _request(tmp_path, reads=reads, credentials=("HF_TOKEN", "ANTHROPIC_API_KEY"))
    before = time.time()

    read = facts(request)

    assert read["reads"] == {str(model): "", str(absent): "is not there"}
    assert read["unset"] == ["ANTHROPIC_API_KEY"] and "a-value" not in json.dumps(read)
    began, ended = read["clock"]
    assert before <= began <= ended <= time.time()


def test_a_node_that_lacks_what_a_branch_reads_or_holds_is_told_each_by_its_name(tmp_path):
    reads = (("the model", "/models/m"), ("the staged tools of the bench", "/cache/tools"))
    request = _request(tmp_path, reads=reads, credentials=("ANTHROPIC_API_KEY", "HF_TOKEN"))
    clock = [1000.0, 1001.0]
    lacking = _answer(reads={"/models/m": "is not there", "/cache/tools": ""}, unset=["HF_TOKEN"], clock=clock)
    whole = _answer(reads={"/models/m": "", "/cache/tools": ""}, unset=[], clock=clock)

    assert needs(request, lacking, 1000.0, 1002.0) == [
        "the model, /models/m, is not there: a branch reads it as the session does at home",
        f"its environment does not hold HF_TOKEN: {NOT_HELD}",
    ]
    assert needs(request, whole, 1000.0, 1002.0) == []
    unasked = needs(request, _answer(reads={}, unset=[], clock=clock), 1000.0, 1002.0)
    assert [said.partition(":")[0] for said in unasked] == [
        "the model, /models/m, was not looked for there",
        "the staged tools of the bench, /cache/tools, was not looked for there",
    ]


@pytest.mark.parametrize(
    ("clock", "off"), [([960.0, 961.0], "40 s"), ([1050.0, 1052.0], "50 s"), ([971.0, 1031.0], None)]
)
def test_a_node_whose_clock_is_far_from_this_machine_s_is_refused(tmp_path, clock, off):
    """An agent's deadline is a time of this machine's clock, read on the node's. The node stamps its clock as it
    starts to read and once it has read; this machine read 1000 before it asked and 1002 once it was answered."""
    found = needs(_request(tmp_path), _answer(clock=clock), 1000.0, 1002.0)

    said = f"its clock is {off} from this machine's, more than the 30 s an agent's deadline and the watch of its"
    assert found == ([] if off is None else [f"{said} heartbeat allow"])


def test_a_node_s_proof_says_what_a_branch_would_lack_there(tmp_path, monkeypatch):
    request = _request(tmp_path, credentials=("HF_TOKEN",))
    lacking = {**_answer(uid=os.getuid(), unset=["HF_TOKEN"]), "probe": {"text": "PROBE"}}
    body = f"cat <<EOF\n{json.dumps(lacking).replace('PROBE', '$probe')}\nEOF"

    found = _proof(monkeypatch, request, body)

    assert found == [f"its environment does not hold HF_TOKEN: {NOT_HELD}"]


def test_an_answer_that_lacks_what_a_branch_needs_keeps_the_problems_it_does_name(tmp_path, monkeypatch):
    """A node on another image carries another module: its image is the cause, and is said before what is missing."""
    request = _request(tmp_path)
    older = {**_answer(uid=os.getuid(), image={"digest": OTHER}), "probe": {"text": "PROBE"}}
    del older["reads"], older["unset"], older["clock"]
    body = f"cat <<EOF\n{json.dumps(older).replace('PROBE', '$probe')}\nEOF"

    found = _proof(monkeypatch, request, body)

    assert found == [
        f"its image is {OTHER}, the session's {DIGEST}",
        "its answer does not say what a branch reads and holds there: KeyError('unset')",
    ]


def test_a_program_a_branch_s_commands_run_is_asked_for_where_this_machine_finds_it(tmp_path, monkeypatch):
    """A command on a node is given this machine's PATH: a node that has the session's interpreter elsewhere would
    run another, or none."""
    python, plain, absent = tmp_path / "python3", tmp_path / "claude", tmp_path / "bin" / "codex"
    python.write_text("#!/bin/sh\n")
    python.chmod(0o755)
    plain.write_text("#!/bin/sh\n")
    plain.chmod(0o644)
    _readers(monkeypatch)
    runs = (("the session's python3", str(python)), ("the agent's CLI", str(plain)), ("another CLI", str(absent)))
    request = _request(tmp_path, runs=runs)

    read = facts(request)

    assert read["runs"] == {
        str(python): "",
        str(plain): "cannot be run by this account there",
        str(absent): "is not there",
    }
    assert needs(request, {**read, "clock": [1000.0, 1001.0]}, 1000.0, 1002.0) == [
        f"the agent's CLI, {plain}, cannot be run by this account there: a branch's commands run it by this machine's PATH",
        f"another CLI, {absent}, is not there: a branch's commands run it by this machine's PATH",
    ]


def test_a_node_whose_line_hands_this_machine_s_environment_on_answers_for_itself(tmp_path, monkeypatch):
    """A scheduler's step gives the node whatever its client was started with. This machine's name and image in it
    would have the node answer with them, and pass on an image it does not run."""
    monkeypatch.delenv("NODE_NAME", raising=False)
    request = _request(tmp_path, node=node_name(), framework="no-such-framework")
    monkeypatch.setenv("NODE_NAME", "home")
    monkeypatch.setenv(IMAGE_REF_VAR, "registry.example/session")
    monkeypatch.setenv(IMAGE_DIGEST_VAR, DIGEST)

    found = prove_node(LaunchLineSandbox(request.node, ("env",)), request, DIGEST)

    assert not [said for said in found if "answers to the name" in said]
    assert [said for said in found if "its image cannot be told" in said], found


def test_a_session_that_found_the_package_by_its_import_path_is_answered_by_a_line_that_brings_none(
    tmp_path, monkeypatch
):
    """A workspace made by ``pip install --target``, or a checkout, is on ``PYTHONPATH`` alone, which an ``ssh`` or a
    ``docker exec`` does not carry over; and the node's shell starts in another directory than the session."""
    roots = import_roots(Path(node_check.__file__).resolve().parents[1])
    monkeypatch.chdir(roots[0].parent)
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([roots[0].name, *map(str, roots[1:])]))
    elsewhere = ("env", "-i", "-C", str(tmp_path), f"PATH={os.environ['PATH']}")
    request, node = _request(tmp_path, node="not-its-name"), LaunchLineSandbox("node-b", elsewhere)
    body = 'echo "$PYTHONPATH" >&2; exit 1'

    found = prove_node(node, request, DIGEST)
    crossed = _proof(monkeypatch, request, body, line=elsewhere)

    assert [said for said in found if "it answers to the name" in said], found
    assert crossed[0].endswith(f": {os.pathsep.join(map(str, roots))}")


def test_a_session_with_no_import_path_of_its_own_sends_the_node_none(tmp_path, monkeypatch):
    """An installed package is found by the interpreter: the node's own import path stays as its container set it."""
    monkeypatch.delenv("PYTHONPATH", raising=False)
    request, body = _request(tmp_path), 'echo "import path: ${PYTHONPATH-none}" >&2; exit 1'
    own = (*LINE, "PYTHONPATH=/of/the/node")

    found = _proof(monkeypatch, request, body, line=own)

    assert found[0].endswith("import path: /of/the/node")


def test_the_session_s_snapshot_of_an_operator_s_tree_is_named_to_the_node(tmp_path, monkeypatch):
    """A session that serves the operator's tree and names no image is identified by its stack, the tree included."""
    monkeypatch.setenv(USER_TREE_ENV, str(tmp_path / "session" / "tree"))
    request, body = _request(tmp_path), 'echo "tree: $HYPERLOOM_USER_TREE" >&2; exit 1'

    assert _proof(monkeypatch, request, body)[0].endswith(f"tree: {tmp_path / 'session' / 'tree'}")


def test_with_no_image_named_the_software_stack_is_what_is_compared(tmp_path, monkeypatch):
    """The session's own digest is its stack's when nobody named its image, and so is the node's."""
    stack = StackIdentity("vllm", "1.0", {"python": "3.12.0", "rocm": "7.0"})
    other = StackIdentity("vllm", "1.0", {"python": "3.12.0", "rocm": "7.1"})
    for name in (IMAGE_REF_VAR, IMAGE_DIGEST_VAR):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("hyperloom.measure.stack_identity.stack_identity", lambda framework: stack)

    image = node_check._image("vllm")

    def found(session: str) -> list[str]:
        return problems(_request(tmp_path), _answer(image=image), uid=1000, image_digest=session, probe="p")

    assert image == {"digest": stack.digest, "source": "stack"} and found(stack.digest) == []
    named = "(its software stack's, since its own environment names no image)"
    assert found(other.digest) == [f"its image is {stack.digest} {named}, the session's {other.digest}"]
    assert found(DIGEST) == [f"its image is {stack.digest} {named}, the session's {DIGEST}"]
