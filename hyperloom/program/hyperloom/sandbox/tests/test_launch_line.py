# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A node's sandbox against launch lines that run on this host: one that starts from an empty environment, as a line
that crosses to another machine does, and ones that never reach a node."""

import json
import base64
import os
import re
import time
from pathlib import Path

import pytest

from hyperloom_common.proctree import running
from hyperloom.sandbox import launch_line
from hyperloom.sandbox.socket import RunSettings, SandboxGone, SandboxUnavailable
from hyperloom.sandbox.launch_line import (
    CLIENT_KEEPS,
    NOT_HELD,
    NOT_HELD_EXIT,
    OF_THIS_MACHINE,
    TEMPLATE,
    LaunchLineSandbox,
    client_environment,
    held_on_node,
)
from hyperloom.sandbox.socket import NODE_NAME_KEY, DirEntry

#: A line that carries nothing of this process's environment across but a PATH.
LINE = ("env", "-i", f"PATH={os.environ['PATH']}")
#: A line that says why it reached no node, as a remote shell's client does.
UNREACHED = ("bash", "-c", "echo 'no route to host' >&2; exit 255", "line")


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def _node(launch: tuple[str, ...] = LINE, **kw) -> LaunchLineSandbox:
    return LaunchLineSandbox("node-b", launch, **kw)


def test_a_command_runs_in_the_directory_and_the_environment_it_is_given(tmp_path):
    settings = RunSettings(envs={"OWN": 'it\'s $HOME\nand "more"'}, cwd=str(tmp_path))

    done = _node().run('pwd; printf "%s" "$OWN" >&2; echo "${HOME:-no home}"; exit 7', settings=settings)

    assert done.exit_code == 7
    assert done.stdout == f"{tmp_path}\nno home\n"
    assert done.stderr == 'it\'s $HOME\nand "more"'


def test_the_environment_and_the_command_are_never_arguments_of_the_launch_line(tmp_path):
    """A process list shows arguments to every account of both machines."""
    seen = tmp_path / "arguments"
    wrapper = tmp_path / "line.sh"
    wrapper.write_text(f'printf "%s\\n" "$@" > {seen}\nexec "$@"\n')

    done = _node(("bash", str(wrapper))).run("echo $OWN", settings=RunSettings(envs={"OWN": "its value"}))

    assert done.stdout == "its value\n"
    assert seen.read_text() == "bash\n-s\n"


def test_a_command_reads_nothing_on_its_standard_input():
    done = _node().run("cat; echo after")

    assert (done.exit_code, done.stdout) == (0, "after\n")


def test_a_command_longer_than_one_argument_may_be_runs():
    long = "x" * 300_000

    done = _node().run(f"word={long}; echo ${{#word}}")

    assert done.stdout == "300000\n"


def test_a_command_in_a_directory_the_node_lacks_fails_and_says_so(tmp_path):
    done = _node().run("echo ran", settings=RunSettings(cwd=str(tmp_path / "absent")))

    assert done.exit_code == 1 and done.stdout == "" and "absent" in done.stderr


def test_a_background_command_returns_at_once_and_keeps_running(tmp_path):
    made = tmp_path / "made"
    start = time.monotonic()

    done = _node().run(f"sleep 0.5; touch {made}", background=True)

    assert done.exit_code == 0 and time.monotonic() - start < 0.4 and not made.exists()
    until = time.monotonic() + 10
    while not made.exists() and time.monotonic() < until:
        time.sleep(0.05)
    assert made.exists()


def test_a_command_past_its_time_limit_is_unavailable():
    with pytest.raises(SandboxUnavailable, match="ran past 0.2 s"):
        _node().run("sleep 5", settings=RunSettings(timeout_sec=0.2))


def test_a_line_past_its_time_limit_is_ended_with_every_process_its_client_started(tmp_path):
    """A line is often a script that starts the client, or a client that starts a proxy: each would keep its
    connection to the node, and a node that does not answer is asked again and again."""
    started = tmp_path / "started"
    line = ("bash", "-c", f"sleep 300 & echo $! > {started}; wait", "line")

    with pytest.raises(SandboxUnavailable, match="ran past 1 s"):
        _node(line).run("true", settings=RunSettings(timeout_sec=1.0))

    child, until = int(started.read_text()), time.monotonic() + 10
    while running(child) and time.monotonic() < until:
        time.sleep(0.05)
    assert not running(child)


def test_a_call_that_names_no_time_limit_has_one_all_the_same(tmp_path, monkeypatch):
    """The handle's file calls give no settings, and no call may wait for ever on a node that stopped answering."""
    monkeypatch.setattr(launch_line, "CALL_LIMIT_SEC", 0.2)
    silent = _node(("bash", "-c", "sleep 30", "line"))

    for call in (
        lambda: silent.run("true"),
        lambda: silent.write_file(str(tmp_path / "written"), b"data"),
        lambda: silent.read_file(str(tmp_path / "written")),
        lambda: silent.copy_out(str(tmp_path / "written"), tmp_path / "copied"),
        lambda: silent.list_entries(str(tmp_path)),
    ):
        start = time.monotonic()
        with pytest.raises(SandboxUnavailable, match="ran past 0.2 s"):
            call()
        assert time.monotonic() - start < 10
    assert not (tmp_path / "copied").exists()
    with pytest.raises(SandboxUnavailable, match="ran past 0.1 s"):
        silent.run("true", settings=RunSettings(timeout_sec=0.1))


def test_a_line_that_reaches_no_node_is_unavailable_and_says_what_the_line_said():
    with pytest.raises(SandboxUnavailable, match="exited 255 and said: no route to host"):
        _node(UNREACHED).run("echo ran")


def test_a_line_that_cannot_be_started_is_unavailable(tmp_path):
    with pytest.raises(SandboxUnavailable, match="did not start"):
        _node((str(tmp_path / "no-such-client"),)).run("echo ran")


def test_output_that_only_looks_like_an_exit_code_is_not_taken_for_one():
    """A client that fails with a number on its standard error brought no line from the node's shell."""
    with pytest.raises(SandboxUnavailable):
        _node(("bash", "-c", "echo 3 >&2; exit 3", "line")).run("echo ran")


@pytest.mark.parametrize(
    ("dies", "said"),
    [
        ("echo partial; kill -9 $$", "exited -9 and said: nothing"),
        ("exit 0", "exited 0 and said: nothing"),
        ('"$@" 2>/dev/null', "exited 0 and said: nothing"),
    ],
    ids=["half way", "at once", "with the node's answer lost"],
)
def test_a_client_that_ends_without_the_node_s_answer_is_no_success_whatever_it_printed(dies, said):
    """The command is longer than a pipe holds: a client that never reads it must not fail the caller another way."""
    with pytest.raises(SandboxUnavailable, match=said):
        _node(("bash", "-c", dies, "line")).run(f": {'x' * 300_000}; echo ran")


def test_a_node_no_call_has_reached_for_long_is_gone_until_one_reaches_it():
    """What ran there may still run when the node answers again: the same handle has to reach it to end it."""
    clock = _Clock()
    node = _node(UNREACHED, clock=clock)

    with pytest.raises(SandboxUnavailable):
        node.run("true")
    clock.now = 599.0
    with pytest.raises(SandboxUnavailable):
        node.run("true")
    clock.now = 600.0
    with pytest.raises(SandboxGone, match="no call reached node-b for 600 s"):
        node.run("true")
    node.launch, clock.now = LINE, 5000.0
    assert node.run("true").exit_code == 0
    node.launch = UNREACHED
    with pytest.raises(SandboxUnavailable):
        node.run("true")
    node.launch = LINE
    node.kill()
    with pytest.raises(SandboxGone, match="node:node-b ended"):
        node.run("true")


def test_a_call_that_reaches_the_node_ends_the_count_of_those_that_did_not():
    clock = _Clock()
    node = _node(UNREACHED, clock=clock)

    with pytest.raises(SandboxUnavailable):
        node.run("true")
    node.launch, clock.now = LINE, 500.0
    assert node.run("true").exit_code == 0
    node.launch, clock.now = UNREACHED, 700.0
    with pytest.raises(SandboxUnavailable):
        node.run("true")


def test_kill_ends_the_handle_and_not_the_node(tmp_path):
    node = _node()
    made = tmp_path / "made"
    node.run(f"sleep 0.3; touch {made}", background=True)

    node.kill()
    node.kill()

    with pytest.raises(SandboxGone, match="node:node-b ended"):
        node.run("true")
    until = time.monotonic() + 10
    while not made.exists() and time.monotonic() < until:
        time.sleep(0.05)
    assert made.exists()


def test_a_file_written_is_read_back_whatever_its_bytes(tmp_path):
    node = _node()
    path = str(tmp_path / "new" / "dir" / "file.bin")
    data = bytes(range(256)) * 4096

    node.write_file(path, data)

    assert Path(path).read_bytes() == data and node.read_file(path) == data
    assert node.copy_out(path, tmp_path / "copy") == len(data) and (tmp_path / "copy").read_bytes() == data
    node.write_file(path, b"")
    assert node.read_file(path) == b""


def test_a_file_the_node_lacks_is_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        _node().read_file(str(tmp_path / "absent"))
    with pytest.raises(FileNotFoundError):
        _node().list_entries(str(tmp_path / "absent"))


def test_entries_are_listed_by_name_without_following_a_link(tmp_path):
    (tmp_path / "b dir").mkdir()
    (tmp_path / "a\nfile").write_bytes(b"12345")
    (tmp_path / "c-link").symlink_to(tmp_path / "b dir")

    assert _node().list_entries(str(tmp_path)) == [
        DirEntry("a\nfile", "file", 5),
        DirEntry("b dir", "dir", (tmp_path / "b dir").lstat().st_size),
        DirEntry("c-link", "link", (tmp_path / "c-link").lstat().st_size),
    ]


def test_the_handle_says_which_node_it_is_and_its_lifetime_is_not_its_own():
    node = _node()

    info = node.info()

    assert node.sandbox_id == info.sandbox_id == "node:node-b"
    assert (info.template, dict(info.metadata)) == (TEMPLATE, {NODE_NAME_KEY: "node-b"})
    node.set_timeout(1)
    assert node.run("true").exit_code == 0


@pytest.mark.parametrize("name", ["NOT A NAME", "1ST", "", "NAME\n", "NAM\u00c9"])
def test_a_name_no_shell_can_export_is_refused_and_not_lost_on_the_way(name):
    with pytest.raises(ValueError, match="no name a shell can export"):
        _node().run("true", settings=RunSettings(envs={name: "1"}))


def test_a_node_without_a_name_or_a_line_is_refused():
    with pytest.raises(ValueError):
        LaunchLineSandbox("node-b", ())
    with pytest.raises(ValueError):
        LaunchLineSandbox("", LINE)


def test_whoever_asked_is_told_once_when_the_node_is_gone():
    """The session leaves the node out of its account then: no branch is placed on a node nothing reaches."""
    clock, told = _Clock(), []
    node = _node(UNREACHED, clock=clock, on_gone=lambda name, why: told.append((name, why)))

    with pytest.raises(SandboxUnavailable):
        node.run("true")
    assert told == []
    clock.now = 600.0
    for _ in range(2):
        with pytest.raises(SandboxGone):
            node.run("true")

    assert len(told) == 1 and told[0][0] == "node-b" and "no call reached node-b for 600 s" in told[0][1]
    node.launch = LINE
    node.run("true")
    node.launch = UNREACHED
    for clock.now in (700.0, 1300.0):
        with pytest.raises((SandboxUnavailable, SandboxGone)):
            node.run("true")
    assert len(told) == 2, "a node that came back and went again is said again"


def _holding(crossed: Path, **held: str) -> tuple[str, ...]:
    """A line to a node whose own environment holds ``held`` and nothing else of this process's, which keeps what the
    line carried to it in ``crossed``."""
    own = (f"{name}={value}" for name, value in held.items())
    return ("env", "-i", f"PATH={os.environ['PATH']}", *own, "bash", "-c", 'tee "$0" | "$@"', str(crossed))


def test_a_credential_is_named_to_the_node_and_its_value_never_crosses(tmp_path):
    """Whatever a line is, what it carries holds no credential's value, whoever put the credential in the command's
    environment. The command gets the node's own."""
    crossed = tmp_path / "crossed"
    proxy = "http://user:home-password@proxy:3128"
    envs = {"ANTHROPIC_API_KEY": "home-key", "HF_TOKEN": "home-token", "OWN": "plain", "HTTPS_PROXY": proxy}
    line = _holding(crossed, ANTHROPIC_API_KEY="node-key", HF_TOKEN="node-token", HTTPS_PROXY="http://node-proxy")
    said = 'echo "$ANTHROPIC_API_KEY $HF_TOKEN $OWN $HTTPS_PROXY"'

    done = _node(line).run(said, settings=RunSettings(envs=envs))

    assert (done.exit_code, done.stdout) == (0, "node-key node-token plain http://node-proxy\n")
    carried = crossed.read_text()
    assert "home-key" not in carried and "home-token" not in carried and "home-password" not in carried
    assert "export OWN=plain" in carried and "in ANTHROPIC_API_KEY HF_TOKEN HTTPS_PROXY;" in carried


def test_a_node_that_lacks_a_named_credential_refuses_the_command_and_says_that_name_alone(tmp_path):
    ran = tmp_path / "ran"
    envs = {"ANTHROPIC_API_KEY": "home-key", "HF_TOKEN": "home-token"}

    done = _node(_holding(tmp_path / "crossed", HF_TOKEN="node-token")).run(
        f"touch {ran}", settings=RunSettings(envs=envs)
    )

    assert done.exit_code == NOT_HELD_EXIT and not ran.exists()
    assert f"{NOT_HELD}: ANTHROPIC_API_KEY (" in done.stderr
    said = done.stdout + done.stderr
    assert "HF_TOKEN" not in said and "node-token" not in said and "home-key" not in said and "home-token" not in said


def test_a_command_in_a_directory_and_one_in_the_background_are_refused_the_same_way(tmp_path):
    ran = tmp_path / "ran"
    line = _holding(tmp_path / "crossed")
    settings = RunSettings(envs={"HF_TOKEN": "home-token"}, cwd=str(tmp_path))

    assert _node(line).run(f"touch {ran}", settings=settings).exit_code == NOT_HELD_EXIT
    assert _node(line).run(f"touch {ran}", background=True, settings=settings).exit_code == NOT_HELD_EXIT

    time.sleep(0.3)
    assert not ran.exists()


def test_a_credential_that_is_empty_here_is_left_to_the_node(tmp_path):
    crossed = tmp_path / "crossed"
    envs = {"ANTHROPIC_CUSTOM_HEADERS": "", "OPENAI_API_KEY": ""}

    done = _node(_holding(crossed, ANTHROPIC_CUSTOM_HEADERS="node-own")).run(
        'echo "$ANTHROPIC_CUSTOM_HEADERS,${OPENAI_API_KEY-unset}."', settings=RunSettings(envs=envs)
    )

    assert (done.exit_code, done.stdout) == (0, "node-own,unset.\n")
    assert "export" not in crossed.read_text() and "for " not in crossed.read_text()


def test_a_node_holds_what_is_named_as_a_credential_and_no_setting():
    held = ("ANTHROPIC_API_KEY", "ANTHROPIC_CUSTOM_HEADERS", "AWS_PROFILE", "HF_TOKEN", "MY_SECRET", "KEY")
    sent = ("ANTHROPIC_BASE_URL", "HL_COMMAND", "GIT_AUTHOR_NAME", "GIT_CONFIG_KEY_0", "MAX_NUM_BATCHED_TOKENS", "PATH")

    assert all(map(held_on_node, held)) and not any(map(held_on_node, sent))
    assert held_on_node("HTTPS_PROXY", "http://user:password@proxy:3128")
    assert held_on_node("ANTHROPIC_BASE_URL", "https://team:password@gateway.example/v1")
    plain = ("http://proxy:3128", "ssh://git@host.example/agent", "http://[not-a-host", "")
    assert not any(held_on_node("HTTPS_PROXY", value) for value in plain)


#: Part of every credential below, none of them real: what may not be in what crosses.
FAKE = "not-a-real-credential"
#: Values that are a credential under a name that does not say so.
UNNAMED = {
    "a token in the user's place of a URL": f"https://{FAKE}@packages.example/simple",
    "a list of such URLs": f"https://packages.example/simple https://{FAKE}@packages.example/simple",
    "an index by its name": f"internal=https://{FAKE}@packages.example/simple",
    "an option with its URL": f"--extra-index-url=https://{FAKE}@packages.example/simple",
    "a package with its source": f"agent@git+https://{FAKE}@host.example/agent",
    "a token after another address": f"ssh://git@host.example,https://{FAKE}@packages.example",
    "a password that is not encoded": f"http://user:{FAKE}/#?@proxy.example:3128",
    "a login with no scheme": f"user:{FAKE}@proxy.example:3128",
    "a login with no user": f":{FAKE}@proxy.example:3128",
    "a login after a host": f"proxy.example:3128,user:{FAKE}@proxy.example:3128",
    "a token of a known form": f"sk-{FAKE}",
    "a header": f"Authorization: Basic {FAKE}",
    "headers": f"X-Team: a team\nx-api-key: {FAKE}",
    "a bearer": f"Bearer {FAKE}",
    "a token with its scheme": f"token sk-{FAKE}",
    "a database's address": f"host=db.example user=user password={FAKE}",
    "an environment file": f"SETTING=1\nAPI_KEY={FAKE}",
    "a private key": "-----BEGIN " + f"PRIVATE KEY-----\n{FAKE}\n-----END " + "PRIVATE KEY-----",
    "a document": f'{{"headers": {{"Authorization": "Bearer {FAKE}"}}}}',
    "a document's password": f'{{"password": "{FAKE}"}}',
    "a document's key, further down": f'[{{"store": {{"region": "here", "accessKey": "{FAKE}"}}}}]',
    "a document's token, of several words": f'{{\n  "auth": {{"token": ["{FAKE}"]}},\n  "retries": 3\n}}',
    "a query": f"https://gateway.example/v1?api_key={FAKE}",
}


@pytest.mark.parametrize("value", UNNAMED.values(), ids=UNNAMED)
def test_a_value_that_reads_as_a_credential_never_crosses_whatever_its_variable_is_called(tmp_path, value):
    crossed = tmp_path / "crossed"
    line = _holding(crossed, SETTING="node-own")

    done = _node(line).run('echo "$SETTING"', settings=RunSettings(envs={"SETTING": value}))

    assert (done.exit_code, done.stdout) == (0, "node-own\n")
    assert FAKE not in crossed.read_text()
    assert client_environment({"SETTING": value}) == {}
    assert client_environment({"SETTING": value}, ("SETTING",)) == {"SETTING": value}


#: What a node is sent as it is: commands, whatever they say, and what only looks like a credential.
PLAIN = (
    f"TOKEN={FAKE} ./run.sh --upstream https://user:{FAKE}@gateway.example",
    f"curl -H 'Authorization: Bearer {FAKE}' https://gateway.example",
    "export MAX_TOKEN=5; vllm serve /models/m --image-token 32000",
    "git clone https://user:not-a-real-password@host.example/agent && pip install ./agent",
    "/opt/sk-learn-models/bin:/usr/bin",
    "vllm:0.1@sha256:0000",
    "registry.example:5000/vllm:0.1@sha256:0000",
    "basic configuration",
    "token --max-token 5",
    "host=db.example port=5432",
    "bin:/opt/python@3/bin",
    "https://host.example:8443/@scope/package?to=a@b.example",
    "internal=https://packages.example/simple",
    "--extra-index-url=https://packages.example/simple",
    "agent@git+https://host.example/agent",
    "agent@git+ssh://git@host.example/agent",
    "ssh://git@host.example/agent",
    "git@host.example:team/agent.git",
    "user@host.example:22",
    "mailto:user@host.example",
    "sha256:" + "0a" * 32,
    '{"max_tokens": 5, "eos_token": "</s>", "contact": "user@host.example"}',
    '{"stop_token": ["<|eot_id|>", "[SEP]"], "image_token": "<image>", "pad_token": "!", "token": null}',
    '{"eot_token": {"content": "<|eot_id|>", "lstrip": false}}',
    '{"time_to_first_token": 0.2, "password": null, "api_key": "", "author": "a team", "key": "a name"}',
    "localhost,127.0.0.1,.example",
)


@pytest.mark.parametrize("value", PLAIN)
def test_a_command_s_text_a_path_and_an_image_cross_as_they_are(value):
    done = _node().run('printf "%s" "$TEXT"', settings=RunSettings(envs={"TEXT": value}))

    assert (done.exit_code, done.stdout) == (0, value)


def test_a_client_is_not_given_a_text_that_says_a_credential_and_keeps_its_paths():
    """A client can do without such a text, or be given it by name; a command cannot run without its own."""
    said = f"serve --upstream https://user:{FAKE}@gateway.example"
    path = "/opt/sk-learn-models/bin"

    assert client_environment({"SERVE_WITH": said, "PATH": path}) == {"PATH": path}
    assert not held_on_node("SERVE_WITH", said)


@pytest.mark.parametrize("key", ["access_token", "auth_token", "bot_token", "refresh_token", "api_token", "stop_token"])
def test_a_token_in_a_document_is_a_credential_unless_it_reads_as_a_tokenizer_s_own(key):
    """The key alone cannot tell: a bot's token and a stop token are named alike."""
    for value in (FAKE, [FAKE], ["</s>", FAKE], {"value": FAKE}, {"content": FAKE}, f"<s>{FAKE}"):
        assert held_on_node("SETTING", json.dumps({"serving": {key: value}})), value
    assert held_on_node("SETTING", '{"password": "<abc>"}'), "only a token is written so"
    for value in (f"<Assertion><ID>{FAKE}</ID></Assertion>", f"<a {FAKE}>", f'["{FAKE}"]', f"[a [{FAKE}]]"):
        assert held_on_node("SETTING", json.dumps({key: value})), "a document or a list in brackets is no mark"


@pytest.mark.parametrize("key", ["auth", "passphrase", "signing_key", "basicAuth", "x-auth", "authorization_code"])
def test_a_document_s_key_that_names_a_credential_as_a_variable_s_name_does_holds_it(key):
    assert held_on_node("SETTING", json.dumps({"registry": {key: FAKE}}))
    assert held_on_node("SETTING", json.dumps({key: {"user": "a team", "value": [FAKE]}}))


#: What a model's directory says of it, in the forms its files write it, with the keys that read most like a credential's.
MODEL_FILES = {
    "config.json": {
        "architectures": ["Qwen3ForCausalLM"],
        "auto_map": {"AutoConfig": "configuration_x.XConfig", "AutoTokenizer": ["tokenization_x.XTokenizer", None]},
        "bos_token_id": 151643,
        "eos_token_id": [151645, 151643],
        "decoder_start_token_id": None,
        "image_token_index": 32000,
        "head_dim": 128,
        "key_dim": 64,
        "num_key_value_heads": 8,
        "attn_implementation": "eager",
        "token_dropout": False,
        "tokenizer_class": "Qwen2Tokenizer",
        "torch_dtype": "bfloat16",
        "quantization_config": {"quant_method": "fp8", "ignored_layers": ["lm_head"], "weight_block_size": [128, 128]},
    },
    "generation_config.json": {
        "max_new_tokens": 512,
        "suppress_tokens": [1, 2],
        "forced_decoder_ids": [[1, 2]],
        "watermarking_config": {"hashing_key": 15485863, "seeding_scheme": "lefthash"},
        "cache_implementation": "static",
        "stop_strings": ["Observation:"],
    },
    "tokenizer_config.json": {
        "added_tokens_decoder": {"151643": {"content": "<|endoftext|>", "special": True}},
        "additional_special_tokens": ["<|im_start|>", "<|im_end|>"],
        "bos_token": {"__type": "AddedToken", "content": "<|begin_of_sentence|>", "lstrip": False},
        "eos_token": "</s>",
        "sep_token": "[SEP]",
        "pad_token": "!",
        "unk_token": None,
        "chat_template": "{% for message in messages %}{{ message['content'] }}{% endfor %}",
        "extra_special_tokens": {"image_token": "<|image_pad|>", "vision_bos_token": "<|vision_start|>"},
        "model_input_names": ["input_ids", "token_type_ids"],
        "special_tokens_map_file": "special_tokens_map.json",
        "tokenizer_file": "tokenizer.json",
    },
    "a model's card": {"author": "a team", "co_authors": ["one", "another"], "authority": "a board", "key": "a name"},
}


@pytest.mark.parametrize("document", MODEL_FILES.values(), ids=MODEL_FILES)
def test_what_a_model_s_files_say_crosses_as_it_is(document):
    assert not held_on_node("SETTING", json.dumps(document))


#: A line whose client hands its own environment on to what it starts on the node, as a scheduler's step does unless
#: it is told otherwise: the node's shell has whatever the client was started with.
HANDS_ON = ("env",)
#: Credentials this process holds: an agent's key, a model hub's token and a knowledge store's.
HOME_CREDENTIALS = {"ANTHROPIC_API_KEY": "home-key", "HF_TOKEN": "home-token", "KB_STORE_TOKEN": "home-store-token"}
PROXY = "http://user:home-password@proxy:3128"
AGENT_SOCKET = "/run/user/agent.socket"
#: A cloud client's profile: a name of the kind a node holds itself, which a line's client is given only by name.
PROFILE = "team-profile"
#: What the node's shell holds of each of the values, one after the other.
HELD_THERE = 'printf "%s|" "${ANTHROPIC_API_KEY-}" "${HF_TOKEN-}" "${KB_STORE_TOKEN-}" "${HTTPS_PROXY-}"'


@pytest.fixture
def credentials_here(monkeypatch):
    """This process holds :data:`HOME_CREDENTIALS`, a proxy's address with a password in it, a cloud client's
    profile, the socket of an ``ssh``'s agent, and a setting that is no credential."""
    for name, value in HOME_CREDENTIALS.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("HTTPS_PROXY", PROXY)
    monkeypatch.setenv("AWS_PROFILE", PROFILE)
    monkeypatch.setenv("SSH_AUTH_SOCK", AGENT_SOCKET)
    monkeypatch.setenv("OWN_SETTING", "plain")


@pytest.mark.usefixtures("credentials_here")
def test_a_client_that_hands_its_environment_on_gives_the_node_the_agent_s_socket_and_no_credential_s_value():
    """A command given no environment reads none of the values there: the client was never given one to hand on.
    What it does hand on is a setting, and the path of a socket that is this machine's."""
    done = _node(HANDS_ON).run(f'{HELD_THERE}; echo "${{AWS_PROFILE-}}|${{SSH_AUTH_SOCK-}}|${{OWN_SETTING-}}"')

    assert (done.exit_code, done.stdout) == (0, f"|||||{AGENT_SOCKET}|plain\n")


def _asks_an_agent(seen: Path) -> tuple[str, ...]:
    """A line shaped as ``ssh`` is: its client reads the socket of its agent itself, noted in ``seen``, and hands
    nothing of its own environment to what it starts on the node but a PATH."""
    return ("bash", "-c", 'printf "%s" "${SSH_AUTH_SOCK-}" > "$0"; exec env -i "PATH=$PATH" "$@"', str(seen))


@pytest.mark.usefixtures("credentials_here")
def test_a_client_that_asks_an_agent_for_its_key_is_started_with_the_agent_s_socket_though_nothing_names_it(tmp_path):
    seen = tmp_path / "seen"

    done = _node(_asks_an_agent(seen)).run(f'{HELD_THERE}; echo "${{SSH_AUTH_SOCK-}}"')

    assert seen.read_text() == AGENT_SOCKET
    assert (done.exit_code, done.stdout) == (0, "||||\n")


@pytest.mark.usefixtures("credentials_here")
def test_a_node_never_given_a_credential_refuses_the_command_that_names_it_whatever_its_client_hands_on(tmp_path):
    ran = tmp_path / "ran"

    done = _node(HANDS_ON).run(f"touch {ran}", settings=RunSettings(envs={"HF_TOKEN": "home-token"}))

    assert done.exit_code == NOT_HELD_EXIT and not ran.exists()
    assert f"{NOT_HELD}: HF_TOKEN (" in done.stderr and "home-token" not in done.stdout + done.stderr


@pytest.mark.usefixtures("credentials_here")
def test_the_client_keeps_what_else_it_signs_in_with_only_where_the_node_s_line_names_it():
    said = f'{HELD_THERE}; echo "${{AWS_PROFILE-}}"'

    assert _node(HANDS_ON).run(said).stdout == "||||\n"
    assert _node(HANDS_ON, client_env=("AWS_PROFILE",)).run(said).stdout == f"||||{PROFILE}\n"


def test_a_client_s_environment_is_this_process_s_less_what_a_node_holds_itself_but_for_an_agent_s_socket():
    held = {**HOME_CREDENTIALS, "HTTPS_PROXY": PROXY, "AWS_PROFILE": PROFILE}
    kept = {"PATH": "/bin", "NO_PROXY": "a", "SSH_AUTH_SOCK": AGENT_SOCKET}

    assert client_environment({**held, **kept}) == kept
    assert client_environment({**held, **kept}, ("AWS_PROFILE", "NOT_SET")) == {**kept, "AWS_PROFILE": PROFILE}
    assert CLIENT_KEEPS == ("SSH_AUTH_SOCK",), "the one name kept without being named"
    assert held_on_node("SSH_AUTH_SOCK"), "by its name it reads as a credential, which is why it is said"


def test_a_client_is_never_given_what_says_which_machine_and_image_this_one_is_even_by_name():
    said = dict.fromkeys(OF_THIS_MACHINE, "home")

    assert set(said) == {"NODE_NAME", "HYPERLOOM_ACTIVE_IMAGE_REF", "HYPERLOOM_ACTIVE_IMAGE_DIGEST"}
    assert client_environment({**said, "PATH": "/bin"}, tuple(said)) == {"PATH": "/bin"}


#: What a client says of its own once the command it started has failed, after everything the node's shell said.
AFTERWARDS = {
    "a scheduler's step": "error: node-b: task 0: Exited with exit code",
    "a container's exec": "command terminated with exit code",
}


@pytest.mark.parametrize("said", AFTERWARDS.values(), ids=AFTERWARDS)
def test_a_client_that_adds_a_line_when_a_command_fails_has_still_reached_the_node(tmp_path, said):
    """A command that failed is no node that was not reached, which after a while is a node that is gone."""
    adds = f'"$@"; code=$?; [ $code = 0 ] || echo "{said} $code" >&2; exit $code'
    node = _node(("bash", "-c", adds, "line", *LINE))

    done = node.run("echo out; echo err >&2; exit 7")

    assert (done.exit_code, done.stdout, done.stderr) == (7, "out\n", "err\n")
    with pytest.raises(FileNotFoundError):
        node.read_file(str(tmp_path / "absent"))
    refused = node.run("true", settings=RunSettings(envs={"HF_TOKEN": "home-token"}))
    assert refused.exit_code == NOT_HELD_EXIT and f"{NOT_HELD}: HF_TOKEN (" in refused.stderr


def test_what_a_child_the_command_left_says_later_does_not_hide_how_the_command_ended():
    done = _node().run("(sleep 0.3; echo late >&2) & echo err >&2; exit 3")

    assert (done.exit_code, done.stderr) == (3, "err\n")


def test_an_exit_code_that_was_cut_is_not_taken_for_a_shorter_one():
    cuts = """{ "$@" 2>&1 >/dev/null; } | head -c -2 >&2"""

    with pytest.raises(SandboxUnavailable):
        _node(("bash", "-c", cuts, "line", *LINE)).run("exit 77")


@pytest.mark.parametrize("background", [False, True])
@pytest.mark.parametrize("in_directory", [False, True])
def test_a_command_the_node_did_not_receive_whole_runs_not_at_all(tmp_path, in_directory, background):
    """A path cut short is another path: what a command would do to it must not be done."""
    made = tmp_path / "made"
    made.mkdir()
    settings = RunSettings(envs={"OWN": "a\n}\nb"}, cwd=str(tmp_path) if in_directory else None)
    command = f"touch {made}/one {made}/another"
    _node(_holding(tmp_path / "crossed")).run(f"true || {command}", settings=settings)
    whole = (tmp_path / "crossed").read_text().replace("true || ", "")
    after = [whole.index(f"{made}/one") + len(f"{made}/one"), whole.index(command) + len(command) + 1]
    assert whole.endswith("}\n")

    for cut in (*after, *range(1, len(whole) - 1, 9), len(whole) - 2):
        line = ("bash", "-c", 'head -c "$0" | "$@"', str(cut), *LINE)
        with pytest.raises(SandboxUnavailable):
            _node(line).run(command, background=background, settings=settings)
    if background:
        time.sleep(0.3)
    assert list(made.iterdir()) == []


def test_a_command_that_prints_an_answer_s_mark_before_the_line_drops_is_no_success(tmp_path):
    crossed = tmp_path / "crossed"
    _node(_holding(crossed)).run("true")
    [mark] = re.findall(r"printf '\\n%s %s\\n' (\w+) ", crossed.read_text())

    with pytest.raises(SandboxUnavailable, match="exited -9"):
        _node().run(f"printf '\\n%s 0\\n' {mark} >&2; kill -9 $PPID; sleep 5")


def test_a_command_s_variables_reach_it_whatever_they_are_called(tmp_path):
    own = {"name": "a", "missing": "b", "code": "c"}
    line = _holding(tmp_path / "crossed", HF_TOKEN="node-token")

    done = _node(line).run(
        'echo "$name $missing $code"; env | grep -c __hl_', settings=RunSettings(envs={**own, "HF_TOKEN": "home-token"})
    )

    assert done.stdout == "a b c\n0\n", "nor is a variable of the wrapper's added to them"


def test_a_login_in_http_s_basic_scheme_is_told_from_a_word_after_basic():
    login = base64.b64encode(f"user:{FAKE}".encode()).decode()

    assert held_on_node("SETTING", f"Basic {login}") and not held_on_node("SETTING", "basic abcdefgh")
