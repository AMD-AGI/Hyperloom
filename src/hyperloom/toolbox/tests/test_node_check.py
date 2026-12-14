# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What a session asks of another node before it places a branch there: the facts read on the node, and where they are
not the session's own. The node is this host behind a launch line that starts from an empty environment."""

import json
import os
from pathlib import Path

import pytest

from hyperloom.common.gpu_power_settings import DeclaredPowerSettings
from hyperloom.measure.declared_hardware import DeclaredHardware
from hyperloom.measure.pins import ActiveImage, ImagePinError, PinnedImage
from hyperloom.measure.runner.hardware import SettingsCheck
from hyperloom.sandbox.card_occupancy import CardReading, Holder
from hyperloom.sandbox.launch_line import LaunchLineSandbox
from hyperloom.toolbox.node_check import NodeRequest, facts, main, private_to, problems, prove_node

DIGEST = "sha256:" + "a" * 64
OTHER = "sha256:" + "b" * 64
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
        "settings": {"problems": []},
    }
    return {**good, **kw}


def _problems(request: NodeRequest, answer: dict) -> list[str]:
    return problems(request, answer, uid=1000, image_digest=DIGEST, probe="p")


def test_a_request_crosses_to_the_node_as_json_with_what_the_session_declares(tmp_path):
    declared = DeclaredHardware(DeclaredPowerSettings(power_cap_w=600.0, perf_level="auto"), "SPX", True)
    request = _request(tmp_path, declared=declared)

    assert NodeRequest.from_json(request.to_json()) == request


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


def _readers(monkeypatch, *, image=DIGEST, reading=CardReading(), check=SettingsCheck()) -> dict:
    """Stand in for what reads the image, the cards' holders and their settings; what each was asked is returned."""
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

    monkeypatch.setattr("hyperloom.measure.pins.pin_session_image", pin)
    monkeypatch.setattr("hyperloom.sandbox.card_occupancy.read_holders", holders)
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
        "image": {"digest": DIGEST},
        "directory": {"private": True},
        "probe": {"text": "p"},
        "cards": {"holders": []},
        "settings": {"problems": []},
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


def test_cards_whose_holders_cannot_be_read_are_said_so(tmp_path, monkeypatch):
    _readers(monkeypatch, reading=CardReading(unavailable="the kernel lists no GPU"))

    assert facts(_request(tmp_path))["cards"] == {"unread": "the kernel lists no GPU"}


def test_the_command_prints_the_facts_of_its_request(tmp_path, monkeypatch, capsys):
    request = _request(tmp_path)
    _readers(monkeypatch)

    assert main([request.to_json()]) == 0
    assert json.loads(capsys.readouterr().out) == facts(request)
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


def _good(request: NodeRequest) -> str:
    answer = _answer(uid=os.getuid())
    return f"cat <<EOF\n{json.dumps({**answer, 'probe': {'text': 'PROBE'}}).replace('PROBE', '$probe')}\nEOF"


def test_a_node_is_proved_by_one_command_in_its_container_that_reads_the_sessions_probe(tmp_path):
    request = _request(tmp_path)
    node = LaunchLineSandbox("node-b", LINE)

    found = prove_node(node, request, DIGEST, python=_interpreter(tmp_path, request, _good(request)))

    assert found == [] and len(Path(request.probe).read_text()) == 32


def test_a_node_with_another_image_is_refused_with_both_digests(tmp_path):
    request = _request(tmp_path)
    node = LaunchLineSandbox("node-b", LINE)

    found = prove_node(node, request, OTHER, python=_interpreter(tmp_path, request, _good(request)))

    assert found == [f"its image is {DIGEST}, the session's {OTHER}"]


def test_a_node_that_is_not_reached_or_cannot_run_the_check_is_refused_with_why(tmp_path):
    request = _request(tmp_path)
    node = LaunchLineSandbox("node-b", LINE)
    unreached = LaunchLineSandbox("node-b", ("bash", "-c", "echo 'no route to host' >&2; exit 255", "line"))
    absent = str(tmp_path / "no-such-python")

    assert "it was not reached" in prove_node(unreached, request, DIGEST)[0]
    assert (
        f"the check did not run there with {absent} (exit 127)" in prove_node(node, request, DIGEST, python=absent)[0]
    )
    failing = _interpreter(tmp_path, request, "echo 'No module named hyperloom' >&2; exit 1")
    assert prove_node(node, request, DIGEST, python=failing) == [
        f"the check did not run there with {failing} (exit 1): No module named hyperloom"
    ]
    garbled = _interpreter(tmp_path, request, "echo not json")
    assert "its answer cannot be read" in prove_node(node, request, DIGEST, python=garbled)[0]
    partial = _interpreter(tmp_path, request, "echo '{}'")
    assert "its answer cannot be read" in prove_node(node, request, DIGEST, python=partial)[0]
