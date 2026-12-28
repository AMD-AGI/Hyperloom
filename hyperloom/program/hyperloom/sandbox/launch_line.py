# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A node of the session's own as a sandbox: its commands run by the line that enters the node's container.

A session that is given other nodes runs a branch's agent on one of them. Such a node is no platform's sandbox: whoever
started the session started the same container there, with the session's directory at the path it has at home, and
gave the session the words that run a command in it (a scheduler's step, ``ssh``, a container runtime's ``exec``).
:class:`LaunchLineSandbox` makes those words a :class:`~hyperloom.sandbox.socket.Sandbox`.

A command and its environment reach the node on the launch line's standard input, never in its arguments: a process
list shows arguments to every account of both machines. The line therefore has to pass its standard input on
(``docker exec -i``, not ``docker exec``). It may be cut on the way when the line drops: the node's shell runs nothing
of a command it did not receive whole.

A credential that its variable's name or a known form gives away does not cross; any other does, as listed below. A
line is whatever the session was given, and what it carries may be kept or passed on along its way.
A variable whose name is a credential's, or whose value reads as one (:func:`held_on_node`), is
named to the node and its value stays here: the node's own environment must hold it, given by whoever started the
node's container, or the node's shell refuses the command with :data:`NOT_HELD_EXIT` and says which names it lacks,
and nothing else.
The line's own client is started without those variables too (:func:`client_environment`): a client may hand its
environment on to what it starts, as a scheduler's step does unless it is told otherwise, and what it was never given
cannot cross. What the client itself authenticates with it keeps: the socket of an ``ssh``'s agent without being
named (:data:`CLIENT_KEEPS`), and whatever else is named beside the node's line by whoever gives the session its
nodes (:attr:`LaunchLineSandbox.client_env`).

What says which machine this one is, and which image it runs (:data:`OF_THIS_MACHINE`), is not given to the client at
all, named or not: a node that was handed it would answer with it in its own place.

What no rule can tell for a credential does cross. Of a variable whose name says nothing: a value of no known form; a
token before a host with no scheme, which reads as a login name does; a secret that a JSON document keeps under a key
that does not name one, as a number, or written as a tokenizer's special token; and text of several words that may be
a command, such as an option and its value. And whatever a command says in its own text, which is sent as it is, or it
could not run. Give a command its credentials in variables named as such.

The node's own shell answers with the command's exit code on a line of its own after the command's standard error.
What follows that line is no part of the answer: a client may add words of its own, as a scheduler's step does when a
command fails. The line opens with a mark made for the call, so nothing a command prints is taken for it. A call that
brings no such line did not reach the node, or lost it: it raises
:class:`~hyperloom.sandbox.socket.SandboxUnavailable`, and :class:`~hyperloom.sandbox.socket.SandboxGone` once no call
has reached the node for :data:`GONE_AFTER_SEC`. A node that is gone may come back, and what ran
there with it: every later call still asks, and one that reaches the node is answered as before, so what was left there
can be ended. Only :meth:`LaunchLineSandbox.kill` ends the handle for good. A command cut by
its time limit is unavailable too: the line's client is ended with every process of its group, and what the command
started on the node may run on, since the end of a client does not end what runs there.

The handle holds nothing of the node: several branches' sandboxes may share one container, so :meth:`kill` ends the
handle and leaves the node's processes to whoever marked them.
"""

from __future__ import annotations

import base64
import json
import os
import re
import secrets
import shlex
import subprocess
import time
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from hyperloom.common.env_safety import AGENT_CLI_SECRET_ENV_NAMES, valid_env_key
from hyperloom.common.image_names import IMAGE_DIGEST_VAR, IMAGE_REF_VAR
from hyperloom.common.process_group import run_in_group
from hyperloom.common.url_userinfo import url_signs_in
from hyperloom_common.credential_names import is_credential_env_name, is_secret_key
from hyperloom_common.secret_values import redact_secret_values
from hyperloom.sandbox.socket import (
    NODE_NAME_ENV,
    NODE_NAME_KEY,
    CommandResult,
    DirEntry,
    EntryKind,
    RunSettings,
    SandboxError,
    SandboxGone,
    SandboxInfo,
    SandboxUnavailable,
)

__all__ = [
    "GONE_AFTER_SEC",
    "NOT_HELD",
    "NOT_HELD_EXIT",
    "OF_THIS_MACHINE",
    "TEMPLATE",
    "CLIENT_KEEPS",
    "LaunchLineSandbox",
    "NodeUnreached",
    "client_environment",
    "held_on_node",
]

#: The template a node's sandbox reports: it was made from none.
TEMPLATE = "node"
#: How long every call may fail to reach the node before the handle counts the node as gone.
GONE_AFTER_SEC = 600.0
#: The time limit of a call that names none, the handle's own file calls among them: no call waits for ever on a
#: node that stopped answering.
CALL_LIMIT_SEC = 120.0
#: The node's shell reads the command from this descriptor, so the command's own standard input is empty.
_COMMAND_FD = 3
#: How a command ends that named a credential the node's own environment does not hold, and what its standard error
#: then says before the names.
NOT_HELD_EXIT = 78
NOT_HELD = "this node's environment does not hold"
_KINDS: Mapping[str, EntryKind] = {"f": "file", "d": "dir", "l": "link"}
_ENCODING = "utf-8"
#: How many random bytes keep a mark or a delimiter of a call apart from whatever the call carries.
_MARK_BYTES = 8
#: ``user:password@host``, with or without a scheme before it and whatever the password holds. A port, a list of paths,
#: a mail address and an image's ``name:tag@sha256:`` digest are none.
_LOGIN_RE = re.compile(
    r"""(?:^|[,;"']|//)(?!mailto:)[^\s/@:,;\\"'{\[]*:(?!/|["']|\d+(?:[/?#,;]|$))\S{1,512}@(?!sha256:)[^\s/@]"""
)
#: The scheme an address opens with, at the end of what stands before its ``://``, and how long one may be.
_SCHEME_RE = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*$")
_SCHEME_LONGEST = 32
#: One header, by its name.
_HEADER_RE = re.compile(r"[ \t]*([A-Za-z][\w-]*):[ \t]+\S.*")
#: One setting of several, as a database's address or an environment file gives them.
_SETTING_RE = re.compile(r"[A-Za-z_][\w.-]*=\S*")
#: How a token given with its scheme, and a private key, open: one value though of several words.
_TOKEN_OR_KEY_RE = re.compile(r"(?i)\s*(?:authorization:|(?:bearer|basic|token)\s+\S+\s*$|-----BEGIN )")
_BASIC_RE = re.compile(r"(?i)\s*basic\s+(\S+)\s*")
#: A special token as a tokenizer writes one, ``<|eot_id|>``, ``</s>``, ``[SEP]`` or a mark or two. No secret is one,
#: nor is a document or a list in brackets, which has more than a name inside.
_SPECIAL_TOKEN_RE = re.compile(r"(?s)<[^<>\s]+>|\[[\w|.-]+\]|.{0,3}")
#: A word of a document's key that a variable's name holds only for what it is part of: ``author``.
_AUTHOR_RE = re.compile(r"(?i)author(?!i[sz])")


def held_on_node(name: str, value: str = "") -> bool:
    """Whether a variable is one a node holds itself, whose value never crosses a launch line: ``name`` is a
    credential's, or ``value`` is one value and a credential or a document that says one: an address that signs in, as
    a proxy's or a gateway's may, a header with a credential's name, what a JSON document keeps under a key that names
    a secret (:func:`_names_secret`), numbers and a tokenizer's special tokens apart, or a token or key of a known
    form (:func:`~hyperloom_common.secret_values.redact_secret_values`).

    A value that is other text, as a command is, is never held for what it says: the command would then not run."""

    if name in AGENT_CLI_SECRET_ENV_NAMES or is_credential_env_name(name):
        return True
    return _is_one_value(value) and _says_credential(value)


def _is_one_value(value: str) -> bool:
    """Whether ``value`` is one word, a token or a key, or nothing but addresses, settings, headers or a JSON document,
    and not text of several words, which may be a command."""

    words = value.split()
    if len(words) == 1 or _TOKEN_OR_KEY_RE.match(value):
        return True
    if all("://" in word or _SETTING_RE.fullmatch(word) for word in words):
        return True
    return all(map(_HEADER_RE.fullmatch, value.strip().splitlines())) or _document(value) is not None


def _document(value: str) -> dict[str, object] | list[object] | None:
    """The JSON object or list ``value`` is, ``None`` for any other text."""

    try:
        document = json.loads(value)
    except ValueError:
        return None
    return document if isinstance(document, (dict, list)) else None


def _keeps_secret(document: object) -> bool:
    """Whether ``document`` keeps a text, or a list or a document that is not of numbers alone, under a key that names a
    secret, at any depth."""

    if isinstance(document, list):
        return any(map(_keeps_secret, document))
    if not isinstance(document, dict):
        return False
    return any(
        _keeps_text(value) and _names_secret(key) and not _is_special_token(key, value)
        for key, value in document.items()
    ) or any(map(_keeps_secret, document.values()))


def _keeps_text(value: object) -> bool:
    """Whether a text that is not empty is in ``value``, at any depth: a number or a switch is no secret."""

    if isinstance(value, dict):
        return any(map(_keeps_text, value.values()))
    if isinstance(value, list):
        return any(map(_keeps_text, value))
    return isinstance(value, str) and bool(value)


def _names_secret(key: str) -> bool:
    """Whether a document's ``key`` names a secret: by the rule for such keys, or, as ``auth``, ``passphrase`` and
    ``signing_key`` do, by the one for a variable's name, which also takes ``author`` for ``auth`` and a bare ``key``."""

    if is_secret_key(key):
        return True
    return key.lower() != "key" and not _AUTHOR_RE.search(key) and is_credential_env_name(key)


def _is_special_token(key: str, value: object) -> bool:
    """Whether ``value``, kept under ``key``, is a tokenizer's special token or a list of them. A model's configuration
    names them as credentials are named (``stop_token``, ``image_token``), so the value says which it is."""

    if isinstance(value, dict):
        value = value.get("content")  # how a tokenizer's configuration writes a token with its settings
    texts = value if isinstance(value, list) else [value]
    return key.lower().endswith("token") and all(
        isinstance(text, str) and _SPECIAL_TOKEN_RE.fullmatch(text) for text in texts
    )


def _is_basic(value: str) -> bool:
    """Whether ``value`` is a user and password as HTTP's basic scheme gives them, and not only a word after "basic"."""

    given = _BASIC_RE.fullmatch(value)
    if given is None:
        return False
    try:
        return b":" in base64.b64decode(given[1], validate=True)
    except ValueError:
        return False


def _addresses(text: str) -> Iterator[str]:
    """Each address in ``text`` from its scheme to the next one's, whatever stands before it: an index's name, an
    option, the package it is the source of."""

    parts = text.split("://")
    for before, after in zip(parts, parts[1:]):
        if scheme := _SCHEME_RE.search(before[-_SCHEME_LONGEST:]):
            yield f"{scheme[0]}://{after}"


def _says_credential(text: str) -> bool:
    """Whether a credential of a known form is anywhere in ``text``; a path is none, whatever its parts look like."""

    words = text.split()
    if len(words) == 1 and words[0].startswith("/") and "://" not in text:
        return False
    if _is_basic(text) or any(map(url_signs_in, _addresses(text))) or any(map(_LOGIN_RE.search, words)):
        return True
    if _keeps_secret(_document(text)):
        return True
    headers = filter(None, map(_HEADER_RE.fullmatch, text.splitlines()))
    return any(is_credential_env_name(header[1]) for header in headers) or redact_secret_values(text) != text


#: What a line's client keeps without being named: the path of the socket an ``ssh`` asks its agent through. It is
#: what that client itself authenticates with and no credential's value, a path that only reads as one by its name
#: (:func:`held_on_node`); and ``ssh`` hands its environment to nothing it starts on the far side.
CLIENT_KEEPS = ("SSH_AUTH_SOCK",)
#: What a machine is told of itself by whoever started it: its name and its image. A node says its own.
OF_THIS_MACHINE = (NODE_NAME_ENV, IMAGE_REF_VAR, IMAGE_DIGEST_VAR)


def client_environment(environ: Mapping[str, str], kept: Collection[str] = ()) -> dict[str, str]:
    """The environment a launch line's client is started with: ``environ`` less every variable a node holds itself
    (:func:`held_on_node`) and every text that says a credential of a known form anywhere, but for
    :data:`CLIENT_KEEPS` and the ``kept`` names; and less :data:`OF_THIS_MACHINE`, whatever ``kept`` names.

    A client may hand its environment on to what it starts on the node, as a scheduler's step does unless it is told
    otherwise: a variable the client was never given cannot cross that way. ``kept`` names what else the client
    itself authenticates with; such a variable is the client's, and goes where the client takes it."""

    keeps = {*CLIENT_KEEPS, *kept}
    return {
        name: value
        for name, value in environ.items()
        if name not in OF_THIS_MACHINE and (name in keeps or not (held_on_node(name, value) or _says_credential(value)))
    }


class NodeUnreached(SandboxError):
    """What ran on a node of the session's own is not known to have ended: the node was not reached, or still runs
    it. Neither unavailable nor gone, which a platform's sandbox may be taken to have ended on: a node's container
    ends nothing by itself, so whoever asked may not go on as if it had."""


@dataclass
class LaunchLineSandbox:
    """The container of the node ``node``, entered by ``launch``: the words that run a command in it, to which
    ``bash -s`` is added. ``on_gone`` is told the node and why when no call has reached the node for
    :data:`GONE_AFTER_SEC`, once until one does.
    ``client_env`` names the variables of this process's environment that the line's own client keeps though a node
    would hold them (:func:`client_environment`), beside :data:`CLIENT_KEEPS`: none unless whoever gave the session
    the node named some."""

    node: str
    launch: tuple[str, ...]
    clock: Callable[[], float] = time.monotonic
    on_gone: Callable[[str, str], None] | None = None
    client_env: tuple[str, ...] = ()
    sandbox_id: str = field(init=False)
    _failing_since: float | None = field(default=None, init=False, repr=False)
    _gone_said: bool = field(default=False, init=False, repr=False)
    _ended: bool = field(default=False, init=False, repr=False)

    def __post_init__(self) -> None:
        if not self.node or not self.launch:
            raise ValueError("a node's sandbox needs the node's name and the line that enters its container")
        self.sandbox_id = f"{TEMPLATE}:{self.node}"

    def info(self) -> SandboxInfo:
        """The handle's id, :data:`TEMPLATE` and the node's name."""
        return SandboxInfo(self.sandbox_id, TEMPLATE, {NODE_NAME_KEY: self.node})

    def run(self, cmd: str, *, background: bool = False, settings: RunSettings = RunSettings()) -> CommandResult:
        """Run a shell command on the node; a background one returns at once with exit code 0 and keeps running.

        Raises:
            ValueError: For an environment name that is no shell name.
            SandboxUnavailable: When the call did not reach the node, lost it, or ran past ``settings.timeout_sec``,
                or past :data:`CALL_LIMIT_SEC` when the settings name no limit.
            SandboxGone: When the handle was ended, or no call has reached the node for :data:`GONE_AFTER_SEC`.
        """

        if self._ended:
            raise SandboxGone(f"sandbox {self.sandbox_id} ended: the handle was ended")
        limit = CALL_LIMIT_SEC if settings.timeout_sec is None else settings.timeout_sec
        mark = f"__hl_exit_{secrets.token_hex(_MARK_BYTES)}__"
        script = _script(cmd, background, settings, mark)
        try:
            # The launch line is the operator's own, given with the session's nodes; no shell reads it here. Its
            # client is given none of this process's credentials that can be told for one: a client that hands its
            # environment on would carry them over.
            done = run_in_group(
                [*self.launch, "bash", "-s"],
                env=client_environment(os.environ, self.client_env),
                stdin_text=script,
                capture_output=True,
                text=True,
                encoding=_ENCODING,
                errors="replace",
                timeout=limit,
            )
        except subprocess.TimeoutExpired as error:
            raise self._unreached(f"a command ran past {limit:g} s") from error
        except OSError as error:
            raise self._unreached(f"the launch line did not start: {error}") from error
        stderr, marked, tail = done.stderr.partition(f"\n{mark} ")
        code, whole, _ = tail.partition("\n")
        if not (marked and whole and code.isdigit()):
            said = done.stderr.strip().splitlines()[-1:] or ["nothing"]
            raise self._unreached(f"the launch line exited {done.returncode} and said: {said[0][:300]}")
        self._failing_since, self._gone_said = None, False
        return CommandResult(int(code), done.stdout, stderr)

    def write_file(self, path: str, data: bytes) -> None:
        """Write ``data`` to ``path`` on the node, creating its parent directories.

        Raises:
            OSError: When the node could not write it.
        """

        target = shlex.quote(path)
        delimiter = f"__hl_data_{secrets.token_hex(_MARK_BYTES)}__"
        encoded = base64.encodebytes(data).decode("ascii")
        command = (
            f"mkdir -p -- \"$(dirname -- {target})\" && base64 -d > {target} <<'{delimiter}'\n{encoded}{delimiter}"
        )
        done = self.run(command)
        if done.exit_code != 0:
            raise OSError(f"{path} could not be written on {self.node}: {done.stderr.strip()}")

    def read_file(self, path: str) -> bytes:
        """The contents of the file at ``path`` on the node.

        Raises:
            FileNotFoundError: When there is no such file.
            OSError: When the node could not read it.
        """

        target = shlex.quote(path)
        done = self.run(f"[ -f {target} ] || exit 44; base64 -w0 -- {target}")
        if done.exit_code == 44:
            raise FileNotFoundError(f"{path} is no file on {self.node}")
        if done.exit_code != 0:
            raise OSError(f"{path} could not be read on {self.node}: {done.stderr.strip()}")
        return base64.b64decode(done.stdout)

    def copy_out(self, path: str, dest: Path) -> int:
        """Copy the file at ``path`` on the node to ``dest`` here and return the byte count. The file crosses in one
        piece: what a session shares with its nodes is on storage both read by path, and is not copied this way."""

        data = self.read_file(path)
        dest.write_bytes(data)
        return len(data)

    def list_entries(self, path: str) -> list[DirEntry]:
        """The entries of the directory ``path`` on the node, sorted by name, each read without following a link.

        Raises:
            FileNotFoundError: When there is no such directory.
            OSError: When the node could not list it.
        """

        target = shlex.quote(path)
        listing = f"[ -d {target} ] || exit 44; find {target} -mindepth 1 -maxdepth 1 -printf '%y\\t%s\\t%f\\0'"
        done = self.run(listing)
        if done.exit_code == 44:
            raise FileNotFoundError(f"{path} is no directory on {self.node}")
        if done.exit_code != 0:
            raise OSError(f"{path} could not be listed on {self.node}: {done.stderr.strip()}")
        entries = []
        for record in filter(None, done.stdout.split("\0")):
            kind, size, name = record.split("\t", 2)
            entries.append(DirEntry(name, _KINDS.get(kind, "other"), int(size)))
        return sorted(entries, key=lambda entry: entry.name)

    def set_timeout(self, timeout_sec: int) -> None:
        """Nothing: a node lives as long as whoever gave it to the session lets it."""

    def kill(self) -> None:
        """End the handle; safe to call again. The node and what runs on it are not the handle's to end: another
        branch's sandbox may share the container, and each ends its own processes by their marks."""

        self._ended = True

    def _unreached(self, why: str) -> SandboxUnavailable | SandboxGone:
        """What a call that did not reach the node raises: unavailable, and gone once none has for too long."""

        now = self.clock()
        if self._failing_since is None:
            self._failing_since = now
        if now - self._failing_since >= GONE_AFTER_SEC:
            gone = f"no call reached {self.node} for {GONE_AFTER_SEC:g} s ({why})"
            if self.on_gone is not None and not self._gone_said:
                self._gone_said = True
                self.on_gone(self.node, gone)
            return SandboxGone(f"sandbox {self.sandbox_id} is gone: {gone}")
        return SandboxUnavailable(f"{self.node} was not reached: {why}")


def _unless_held(names: Sequence[str]) -> list[str]:
    """The lines that open the node's refusal of a command whose environment names the credentials ``names``: it runs
    only where the node's own environment holds each of them, and the refusal says the missing names alone."""

    return [
        "__hl_missing=",
        f"for __hl_name in {' '.join(names)}; do",
        '[ -n "${!__hl_name:-}" ] || __hl_missing="$__hl_missing $__hl_name"; done',
        'if [ -n "$__hl_missing" ]; then',
        f'echo "{NOT_HELD}:$__hl_missing (their values are not sent to a node: whoever starts its container gives them)" >&2',
        f"__hl_code={NOT_HELD_EXIT}",
        "else",
    ]


def _script(cmd: str, background: bool, settings: RunSettings, mark: str) -> str:
    """What the node's shell reads on its standard input: the environment, the directory, the command on a descriptor
    of its own, and the line that says after ``mark`` how it ended. A variable the node holds itself
    (:func:`held_on_node`) is named and its value not sent; one that is empty here is left to the node.

    All of it is one group, which the shell reads to its end before it runs any of it. Its own variables open with
    ``__hl_``: the command's are set in the same shell, and must reach it as they were given."""

    lines, held = [], []
    for name, value in (settings.envs or {}).items():
        if not valid_env_key(name):
            raise ValueError(f"{name!r} is no name a shell can export")
        if not held_on_node(name, value):
            lines.append(f"export {name}={shlex.quote(value)}")
        elif value:
            held.append(name)
    delimiter = f"__hl_command_{secrets.token_hex(_MARK_BYTES)}__"
    fd = _COMMAND_FD
    if background:
        shell = f"setsid nohup bash /dev/fd/{fd} {fd}<<'{delimiter}' >/dev/null 2>&1 </dev/null &"
        ended = "__hl_code=0"
    else:
        shell = f"bash /dev/fd/{fd} {fd}<<'{delimiter}' </dev/null"
        ended = "__hl_code=$?"
    run = [shell, cmd, delimiter, ended]
    if settings.cwd is not None:
        run = [f"if cd -- {shlex.quote(settings.cwd)}; then", *run, "else __hl_code=1; fi"]
    if held:
        run = [*_unless_held(held), *run, "fi"]
    said = [f"printf '\\n%s %s\\n' {mark} \"$__hl_code\" >&2", 'exit "$__hl_code"']
    return "\n".join(["{", *lines, *run, *said, "}", ""])
