# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The file that names a session's other nodes: what it gives, and what in it is refused with the file's name."""

import json
from pathlib import Path

import pytest

from hyperloom.session.nodes import NODES_ENV, GivenNode, given_nodes, read_nodes

LAUNCH = ["ssh", "node-b", "docker", "exec", "-i", "session"]
NODE_B = {"name": "node-b", "cards": [0], "launch": LAUNCH}


def _file(tmp_path: Path, document: object) -> Path:
    path = tmp_path / "nodes.json"
    path.write_text(document if isinstance(document, str) else json.dumps(document))
    return path


def _nodes(*nodes: object) -> dict[str, object]:
    return {"nodes": list(nodes)}


def test_the_nodes_are_given_in_the_files_order_with_their_cards_and_launch_lines(tmp_path):
    path = _file(
        tmp_path,
        _nodes(
            {"name": "node-c", "cards": [4, 5], "launch": ["srun", "-w", "node-c", "enter"]},
            {"name": "node-b", "cards": [0], "launch": LAUNCH},
        ),
    )

    assert read_nodes(path, "node-a") == (
        GivenNode("node-c", (4, 5), ("srun", "-w", "node-c", "enter")),
        GivenNode("node-b", (0,), tuple(LAUNCH)),
    )


def test_a_file_with_no_node_gives_none(tmp_path):
    assert read_nodes(_file(tmp_path, _nodes()), "node-a") == ()


def test_a_node_may_name_the_variables_its_line_s_own_client_keeps_and_none_does_by_itself(tmp_path):
    path = _file(tmp_path, _nodes({**NODE_B, "client_env": ["AWS_PROFILE"]}, {**NODE_B, "name": "node-c"}))

    named, unnamed = read_nodes(path, "node-a")

    assert named == GivenNode("node-b", (0,), tuple(LAUNCH), ("AWS_PROFILE",))
    assert unnamed.client_env == ()


@pytest.mark.parametrize(
    ("document", "said"),
    [
        ("{nodes", "is not JSON"),
        ([], 'one key, "nodes", a list'),
        ({"nodes": {}}, 'one key, "nodes", a list'),
        ({"nodes": [], "more": 1}, 'one key, "nodes", a list'),
        (_nodes("node-b"), "node 1: a node is a JSON object"),
        (_nodes({"name": "node-b", "cards": [0]}), "missing ['launch']"),
        (_nodes({"name": "node-b", "cards": [0], "launch": LAUNCH, "gpus": 8}), "unknown ['gpus']"),
        (_nodes({"name": "node b", "cards": [0], "launch": LAUNCH}), "a word without spaces"),
        (_nodes({"name": "", "cards": [0], "launch": LAUNCH}), "a word without spaces"),
        (_nodes({"name": "node-b", "cards": [], "launch": LAUNCH}), "at least one card number"),
        (_nodes({"name": "node-b", "cards": [0, True], "launch": LAUNCH}), "at least one card number"),
        (_nodes({"name": "node-b", "cards": [-1], "launch": LAUNCH}), "at least one card number"),
        (_nodes({"name": "node-b", "cards": "0,1", "launch": LAUNCH}), "at least one card number"),
        (_nodes({"name": "node-b", "cards": [1, 1], "launch": LAUNCH}), "a card of node-b is given twice"),
        (_nodes({"name": "node-b", "cards": [0], "launch": "ssh node-b"}), "a list of at least one word"),
        (_nodes({"name": "node-b", "cards": [0], "launch": []}), "a list of at least one word"),
        (_nodes({"name": "node-b", "cards": [0], "launch": ["ssh", ""]}), "a list of at least one word"),
        (_nodes({**NODE_B, "client_env": "AWS_PROFILE"}), "client_env of node-b is a list of the names"),
        (_nodes({**NODE_B, "client_env": ["AWS_PROFILE", "A=b"]}), "client_env of node-b is a list of the names"),
        (_nodes({**NODE_B, "client_env": [""]}), "client_env of node-b is a list of the names"),
    ],
)
def test_what_cannot_be_read_is_refused_with_the_files_name(tmp_path, document, said):
    path = _file(tmp_path, document)

    with pytest.raises(ValueError) as refused:
        read_nodes(path, "node-a")

    assert str(path) in str(refused.value) and said in str(refused.value)


def test_a_name_given_twice_and_the_home_nodes_are_refused(tmp_path):
    node = {"name": "node-b", "cards": [0], "launch": LAUNCH}

    with pytest.raises(ValueError, match="node 2: the name node-b is given twice"):
        read_nodes(_file(tmp_path, _nodes(node, {**node, "cards": [1]})), "node-a")
    with pytest.raises(ValueError, match="node 1: node-b is the node the session runs on"):
        read_nodes(_file(tmp_path, _nodes(node)), "node-b")


def test_a_file_that_is_not_there_is_the_callers_to_report(tmp_path):
    with pytest.raises(OSError):
        read_nodes(tmp_path / "absent.json", "node-a")


def test_a_leg_is_given_the_nodes_of_the_file_its_environment_names_and_none_without_one(tmp_path):
    path = _file(tmp_path, _nodes({"name": "node-b", "cards": [0, 1], "launch": LAUNCH}))

    assert given_nodes({NODES_ENV: str(path)}, "node-a") == (GivenNode("node-b", (0, 1), tuple(LAUNCH)),)
    assert given_nodes({}, "node-a") == () and given_nodes({NODES_ENV: ""}, "node-a") == ()


def test_a_file_a_leg_cannot_use_is_refused_with_the_variables_name(tmp_path):
    """A later leg may run on a node the earlier leg's file names as another one."""
    path = _file(tmp_path, _nodes({"name": "node-b", "cards": [0], "launch": LAUNCH}))

    with pytest.raises(ValueError, match=f"{NODES_ENV}: .*node-b is the node the session runs on"):
        given_nodes({NODES_ENV: str(path)}, "node-b")
    with pytest.raises(ValueError, match=f"{NODES_ENV}: .*absent.json"):
        given_nodes({NODES_ENV: str(tmp_path / "absent.json")}, "node-a")
