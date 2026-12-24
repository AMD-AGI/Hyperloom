# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""arbor_trace.py — trajectory recorder for Arbor sessions.

Arbor's orchestrator is Claude Code itself, so there is no Python loop to
instrument. Everything the agent does arrives here through two channels:

  * **Hooks** (``hook`` subcommand) — Claude Code invokes this file on every
    tool call, prompt, subagent finish, and session boundary. Passive: the
    agent's prompt is untouched, so recording cannot change what is measured.
  * **Marks** (``mark`` subcommand) — four explicit calls in the slash-command
    markdown carry the intent that is not recoverable from the filesystem:
    which branch was picked, what the hypothesis was, how a gate resolved.

Design contract, inherited from Hyperloom's ``orchestrator/trace``:

  * **Best-effort I/O.** Every entry point swallows its own exceptions and
    exits 0. A recorder fault must never abort the run — a hook that raises
    can kill a five-hour GPU session, which is a far worse outcome than a
    missing trace line.
  * **Redacted before disk.** Tool inputs carry ``docker exec -e KEY=...``
    and the process environment carries a live gateway subscription key, so
    :func:`redact` runs on everything on the way out.
  * **Bounded.** A TraceLens dump or a profiling log is tens of megabytes.
    Large fields are head/tail clipped with the dropped byte count recorded.
  * **Stdlib only.** Matches bench.py's constraint: Python 3.10+, no
    third-party dependencies, because this runs on hosts where nothing is
    installed.

Written artifacts live under ``<session_dir>/reports/trace/``, mirroring
Hyperloom's layout so both harnesses join on one schema.
"""

from __future__ import annotations

# Import budget is load-bearing, not style. `hook` runs twice per tool call, in a
# fresh interpreter each time, so every module imported here is latency the user
# feels on every action the agent takes. `hashlib`, `subprocess`, and `typing`
# each cost milliseconds to import and none is needed on the hook path, so they are
# imported inside the functions that actually use them. `Any` is named for the
# annotations alone: `from __future__ import annotations` leaves them unevaluated
# strings, and the import below is in a branch that never runs.
import fcntl
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

_WORD_KEY = "key"
_CMD_MARK = "mark"
_KEEP_PREFIX_REDACTED = r"\1[REDACTED]"
_WORD_SECRET = "secret"
_WORD_AUTH = "auth"
_WORD_TOKEN = "token"
_NON_CAPTURING = "(?:"
_UTF8 = "utf-8"
_UNKNOWN = "unknown"
_REPORTS_DIR = "reports"
_TRACE_DIR = "trace"
_POST_TOOL_USE = "PostToolUse"
_EVENTS_FILE = "events.jsonl"
_CMD_HOOK = "hook"

TYPE_CHECKING = False  # a type checker reads the branch; the interpreter never imports `typing` here
if TYPE_CHECKING:
    from typing import Any

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

#: Pointer written by ``mark session-start``. Hooks have no way to learn the Arbor session directory on their own — the
#: slash command creates it at run time from a UTC timestamp — so the pointer is the handoff between them.
#:
#: Scoped by hostname because ``$HOME`` is NFS and shared across every compute node: two campaigns running in parallel
#: (say an Opus run and a Sonnet run) would otherwise write the same file, and the loser would read the winner's
#: session_dir and file its trajectory into the other campaign's directory. The host stamp inside the file catches the
#: read, but only after the write has already clobbered the other job's pointer.
POINTER_PATH = Path.home() / ".arbor" / f"current_session.{os.uname().nodename}"

#: Used when no pointer exists and ``session_root`` is not host-writable.
#: Losing the trajectory is worse than filing it under the Claude session id.
FALLBACK_ROOT = Path.home() / ".arbor" / "trajectories"

#: Per-field clip budget. Large enough to keep a full patch or a server log
#: tail intact, small enough that a profiling session's stdout cannot fill a
#: disk. Clipped fields keep head and tail plus a byte count of what went.
MAX_FIELD_BYTES = 32_768

#: Rotate ``events.jsonl`` past this size. A `/loop` session runs for days.
MAX_EVENTS_BYTES = 256 * 1024 * 1024

#: Mark kinds accepted by ``mark``. Closed so a typo surfaces as a rejected
#: mark rather than a silently unjoinable row.
VALID_MARK_KINDS = frozenset({"session-start", "branch", "gate", "escalation", "note"})

#: Gate outcomes, matching the vocabulary in hyperloom-optimize.md.
VALID_DECISIONS = frozenset({"KEEP", "REVERT"})

#: What reading a file as JSON raises: the file is not there or cannot be opened (OSError), its bytes are not
#: UTF-8 or its text is not JSON (ValueError), or its nesting is deeper than the interpreter follows.
_UNREADABLE = (OSError, ValueError, RecursionError)

#: What a file operation raises: the system's refusal (OSError), or a path or a text that cannot be encoded.
_FILE_ERRORS = (OSError, ValueError)


class _Recorder:
    """Where an error that a handler passes over came from, at debug level, on the logger ``arbor_trace``.

    Nothing here loads ``logging``: the hook runs in a fresh interpreter twice a tool call, and a process that
    never loaded it has no handler a debug record could reach, so a hook that fails costs what it cost before.
    A process that did load it (a collector, a test) gets the record when it asks for debug records: the error's
    type and the frames it passed through, never its words, which can quote what a turn wrote before redaction.
    Without ``exc_info`` nothing is recorded. Held as ``_logger``: lint reads a call on that name as a record.
    """

    def debug(self, what: str, *, exc_info: bool = True) -> None:
        logging = sys.modules.get("logging")
        if logging is None:
            return
        logger = logging.getLogger("arbor_trace")
        if not (exc_info and logger.isEnabledFor(logging.DEBUG)):
            return
        import traceback

        kind, _error, tb = sys.exc_info()
        logger.debug("%s: %s\n%s", what, getattr(kind, "__name__", kind), "".join(traceback.format_tb(tb)))


_logger = _Recorder()


# ---------------------------------------------------------------------------
# Redaction — Hyperloom's patterns verbatim, then Arbor's additions
# ---------------------------------------------------------------------------


# Source: hyperloom/orchestrator/trace/conversation_trace.py:69-86. Kept
# byte-identical so a value masked in one harness is masked in the other;
# divergence here would mean a credential that Hyperloom scrubs survives an
# Arbor run of the same session.
def _keep_numeric(match: "re.Match[str]") -> str:
    """Redact a labelled value unless it is purely a number."""
    label, value = match.group(1), match.group(0)[match.end(1) - match.start(0) :]
    if re.fullmatch(r"[\d_,.]+", value):
        return match.group(0)
    return f"{label}[REDACTED]"


_REDACT_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    # Authorization: Bearer <token>
    (re.compile(r"(?i)(bearer\s+)[A-Za-z0-9\-_.=]{8,}"), _KEEP_PREFIX_REDACTED),
    # Provider key prefixes: ak-, sk-, pk-, sk-lf-, pk-lf- ...
    (re.compile(r"\b((?:ak|sk|pk)-(?:lf-)?)[A-Za-z0-9\-_]{6,}"), _KEEP_PREFIX_REDACTED),
    # GitHub tokens: ghp_, gho_, ghs_, ghr_, github_pat_
    (re.compile(r"\b(gh[pousr]_|github_pat_)[A-Za-z0-9_]{10,}"), _KEEP_PREFIX_REDACTED),
    # KEY=value / TOKEN=value / SECRET=value / PASSWORD=value (env shape)
    (
        re.compile(
            r"(?i)\b([A-Z0-9_]*"
            r"(?:API_?KEY|TOKEN|SECRET|PASSWORD|AUTH|CREDENTIAL)"
            r"[A-Z0-9_]*\s*[=:]\s*)"
            r"[^\s,;'\"]+"
        ),
        # Callable, not a literal: a bare number is never a credential, but
        # "TOKEN" matches the field names token *counters* use: redacted, a
        # counter reads `subagent_tokens: [REDACTED]`, which quietly destroys
        # the per-subagent usage the cost metrics want. Keep numeric
        # values, redact everything else.
        _keep_numeric,
    ),
)

# Arbor addition: an LLM gateway may take its key in a header rather than in any
# shape above, and that header is in this process's own environment — so it
# reaches disk through `env`, `docker exec -e`, and settings dumps unless it is
# named explicitly.
_REDACT_PATTERNS_ARBOR: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"(?i)(Ocp-Apim-Subscription-Key\s*[=:]\s*)[^\s,;'\"]+"),
        _KEEP_PREFIX_REDACTED,
    ),
)

# Arbor hardening: more shapes, in addition to (never instead of) Hyperloom's. Every value a rule below finds under a
# secret name is replaced unless `_KEEP_VALUE` says it is not a credential. Where the line is drawn, and why (the same
# line as the records redactor, arbor/collect/records.py, where the two can agree):

#   * A name is secret when its LAST word is a credential word of `_SECRET_WORDS`: `HF_TOKEN`, `db.password`,
#     `x-api-key`, `privateKey`, `client_secret`. A `key` counts only with a credential word before it (`api_key`,
#     `access-key`, `secretKey`, `subscription_key`), or as the end of an upper-case environment entry (`STRIPE_KEY=v`,
#     `"WANDB_KEY": "v"`; not the Python constant `LAUNCH_KEY = "launch"`): a bare or lower-case `key` names a field, a
#     cache or a metric (`metric_key`, `--key CONFIG_KEY`, `openssl -key server.key`), and stays readable.
#     A word in the middle (`TOKEN_MODE`) or inside a longer word (`tokens`, `tokenizer`, `author`) names a counter or a
#     setting. Names that end in `token` and say the token is text (`eos_token`, `max_token`, `first_token`;
#     `_NOT_SECRET_NAME`, records.py's list) are not secret.

#     Under any name that ends in `token`, a value shorter than 8 characters or with white space in it is text, as
#     records.py reads it (a trailing line break is dropped first; JSON escapes such as `\n` or `\u7406` are read
#     first): logprobs hold `{"token": " the"}`; a token credential is longer, with no space.
#     Only the VALUE after a name and `=` or `:` (or after a flag) is replaced, never a bare word. After a QUOTED name
#     only a quoted value counts: JSON holds no bare string, so `{"token": token_var}` is code.

#   * A bare number, a boolean, an empty value, a placeholder or special token (`<pad>`, `</s>`, `[UNK]`) and the marker
#     itself are kept: none is a credential, and keeping the marker makes `redact` idempotent. A QUOTED number is
#     replaced: `password = "12345678"` is a password.
#   * A value with no name is redacted only where its prefix is specific: `hf_` + 30 or more letters and digits,
#     `AKIA`/`ASIA` + exactly 16 upper-case letters and digits, `xox?-` (Slack), a PEM private-key block, and a JWT:
#     three dot-separated base64url parts, the first starting with `eyJ` (the base64 of `{"`). A bare 40-hex commit id,
#     a UUID, a path or a long base64 blob has no such prefix and stays readable: entropy alone does not tell a key from
#     a digest or from model output.

# Speed and safety: every quantifier is bounded or is one run over one character class, and none is nested in another
# unbounded one, so no input backtracks catastrophically. A name is taken whole and once (the `(?=(?P<n>...))(?P=n)`
# idiom is an atomic group, which Python 3.10 lacks), and patterns start with a literal where they can, so the engine
# skips ahead.
_MARK = "[REDACTED]"

#: The words before `key` that make it a credential's name.
_KEY_WORDS = ("api", "access", _WORD_SECRET, "private", _WORD_AUTH, "subscription", "client")
#: The words a secret name ends in, matched in any case: credential words, and
#: `<key word>key(s)` with `_`, `-`, `.` or nothing between (camelCase
#: `privateKey` is `privatekey`). Each entry is (regex, width).
_SECRET_WORDS = tuple(
    (w, len(w))
    for w in (
        _WORD_SECRET,
        "secrets",
        "password",
        "passwords",
        "passwd",
        "passphrase",
        "credential",
        "credentials",
        _WORD_TOKEN,
        _WORD_AUTH,
        "authorization",
    )
) + tuple(
    (word + sep + "keys" * (plural == "s") + _WORD_KEY * (plural == ""), len(word) + (sep != "") + 3 + len(plural))
    for word in _KEY_WORDS
    for sep in ("", r"[_.\-]")
    for plural in ("", "s")
)
#: "The name just taken ends in a secret word": one fixed-width lookbehind per
#: width (a lookbehind must have one width).
_ENDS_SECRET = (
    _NON_CAPTURING
    + "|".join(
        "(?<=(?i:" + "|".join(w for w, width in _SECRET_WORDS if width == n) + "))"
        for n in sorted({width for _, width in _SECRET_WORDS})
    )
    + ")"
)
#: An upper-case environment name that ends in `_KEY`: `STRIPE_KEY`, `WANDB_KEY`.
#: Only as an environment entry: `NAME=v` (no space before `=`) or a quoted
#: `"NAME": "v"`. A Python constant (`LAUNCH_KEY = "launch"`) stays.
_ENV_KEY = r"[A-Z][A-Z0-9_]{0,123}_KEY"
#: Names that end in `token` and name no credential (records.py's list): a
#: tokenizer's special tokens, a count, a position in a sequence.
_NOT_SECRET_NAME = (
    r"(?i)(?:^|[_\-.])(?:eos|bos|pad|unk|sep|cls|mask|special|per|max|min|num|total|prompt|completion|valid|"
    r"invalid|next|prev|first|last|end|stop|generated|sampled|decoded?|draft|spec|speculative|accepted|"
    r"rejected|(?:next|prev)[_-]?page)[_-]?token\Z"
)
#: A whole name (letters, digits, `_`, `.`, `-`), taken atomically.
_NAME = r"(?<![A-Za-z0-9_.\-])(?=(?P<n>[A-Za-z0-9_.\-]{1,128}))(?P=n)"
#: The end of a quoted name: its quote, and `]` after `os.environ["X"]`.
_QUOTE_END = r"\\?[\"']\]?"
#: `=` or `:` between a name and its value (not `==`, `::`).
_ASSIGN = r"[ \t]{0,8}[=:](?![=:])[ \t]{0,8}"


def _value(tag: str, bare: bool = True) -> str:
    """A value after a name or a flag: quoted ("..." or '...', or \"...\"
    inside a JSON string) or, if ``bare``, bare. Its groups are named
    v1<tag>..v4<tag>; v4 is the bare one. A bare value never starts with `{`,
    `[` or `(` (that opens a nested value or a call, not a credential), and
    never holds a backtick (the end of inline code in Markdown)."""
    quoted = (
        r"\\\"(?P<v1" + tag + r">[^\"\\\n]{1,4096})\\\""
        r"|\"(?P<v2" + tag + r">(?:[^\"\\\n]|\\.){1,4096})\""
        r"|'(?P<v3" + tag + r">[^'\n]{1,4096})'"
    )
    if bare:
        quoted += r"|(?!\\[\"']|[\[{(])(?P<v4" + tag + r">(?:[^\s,;'\"`\\]|\\(?![\"'])){1,4096})"
    return _NON_CAPTURING + quoted + ")"


#: Values kept under a secret name. Patterns from here on are compiled on first
#: use (`_compiled`), not at import: see `_ARBOR_RULES`.
_KEEP_QUOTED = (
    r"(?:(?i:true|false|null|none)"
    r"|\[[A-Za-z_\-]{1,24}\]"  # [REDACTED], [UNK], [PAD]
    r"|<[^<>\s]{1,64}>)?"  # <redacted>, <pad>, </s>, <|endoftext|>, <your-key>; or nothing
)
_KEEP_VALUE = (
    r"(?:[\d_,.]*|" + _KEEP_QUOTED + r")"  # and a bare number (Hyperloom keeps these too)
    r"[\]})]{0,8}"  # and the brackets that close it in bare JSON or code: `true}`
)
#: A dict key, or an argv flag, whose value is a credential.
_SECRET_NAME = _ENDS_SECRET + r"\Z"
#: Cheap gate for names and rules: every secret name holds one of these.
_SECRET_NEEDLES = (_WORD_KEY, _WORD_TOKEN, _WORD_SECRET, "pass", "credential", _WORD_AUTH)
_USER_FLAGS = ("-u", "--user")


def _keep(value: str, quoted: bool = False) -> bool:
    return _compiled(_KEEP_QUOTED if quoted else _KEEP_VALUE).fullmatch(value) is not None


def _token_text(name: str, value: str) -> bool:
    """A value under a name that ends in `token` that is a piece of text, not a
    credential: shorter than 8 characters, or with white space in it (as
    records.py reads it, after a trailing line break is dropped and, in JSON
    text, the escapes are read). A logprob's `{"token": " the"}` stays;
    `HF_TOKEN` and `--hf-token` values are longer and have no space."""
    value = value.rstrip("\r\n")
    return name[-5:].lower() == _WORD_TOKEN and (len(value) < 8 or any(c.isspace() for c in value))


def _unescaped(value: str) -> str:
    """A double-quoted value with its escapes read (`\\n`, `\\u7406`), as JSON
    reads it; the value as it is if it is not JSON text."""
    if "\\" not in value:
        return value
    try:
        return json.loads('"' + value + '"', strict=False)
    except ValueError:
        return value


def _mask_value(match: "re.Match[str]") -> str:
    """Replace the match's value group (any group named v*) unless it is kept,
    or the name (group n) is one that names no credential."""
    groups = match.groupdict()
    name = groups.get("n")
    if name and (
        _compiled(_NOT_SECRET_NAME).search(name)
        or (
            name.endswith("_KEY")
            and _compiled(_SECRET_NAME).search(name) is None
            and _compiled(_ENV_KEY).fullmatch(name) is None
        )
    ):
        return match.group(0)
    for group, value in groups.items():
        if group[0] == "v" and value is not None:
            text_value = _unescaped(value) if group == "v2q" else value  # JSON text: the name is quoted too
            if _keep(value, quoted=group[:2] in ("v1", "v2", "v3")) or (
                name
                and (
                    _token_text(name, value)
                    or (
                        # text only once its escapes are read: the text rules must see what the escapes hid (`\\nghp_`)
                        _token_text(name, text_value) and redact(text_value) == text_value
                    )
                )
            ):
                return match.group(0)
            start, end = match.span(group)
            base = match.start(0)
            text = match.group(0)
            return text[: start - base] + _MARK + text[end - base :]
    return match.group(0)


def _mask_pem(match: "re.Match[str]") -> str:
    return match.group(1) + _MARK + (match.group(2) or "")


#: The `-` that starts a flag: at the start, or after white space, a quote,
#: `[`, `(`, `=` or `,` (not inside a word or Markdown: `-token` in prose).
_FLAG_START = r"-(?<![^\s\"'\[(=,]-)"

# Each Arbor rule is (needles, pattern, replacement). It runs only when one of its lower-case needles is in the
# lower-cased input, and its pattern is compiled on first use (`_compiled`). A hook is a fresh interpreter on every tool
# call, so a rule the input cannot match costs neither a compile nor a scan.
#
# These rules run before Hyperloom's. Its AUTH rule would otherwise take the scheme word (`Authorization: [REDACTED]
# <credentials>`) and leave the credentials; and when a URL's user is a secret word (`https://api_token:pw@`), its rule
# must take the redacted rest in the same pass, or `redact` is not idempotent.
_ARBOR_RULES_FIRST: tuple[tuple[tuple[str, ...], str, object], ...] = (
    # URL user info: scheme://user:password@host, redis://:password@host (the
    # user name stays)
    (("://",), r"://[^\s:/@'\"]{0,256}:(?P<v>[^\s/@'\"]{1,256})@", _mask_value),
    # Authorization: Basic|Token|Negotiate|NTLM <credentials>
    (
        ("authorization",),
        r"[Aa](?<![A-Za-z0-9_][Aa])(?i:uthorization)[\"']?[ \t]{0,8}[=:][ \t]{0,8}[\"']?"
        r"(?i:basic|token|negotiate|ntlm)[ \t]+(?P<v>[A-Za-z0-9+/._~\-]{4,4096}=*)",
        _mask_value,
    ),
)

_ARBOR_RULES: tuple[tuple[tuple[str, ...], str, object], ...] = (
    # PEM private-key block, with or without its END line.
    (
        ("private key",),
        # Up to 8 armor header lines (`Version: Tool v2 (GNU/Linux)`,
        # `Comment: https://...`), then the body: base64, white space, `\` (a
        # `\n` in JSON text) and `Proc-Type:`/`DEK-Info:` lines; it stops at the
        # next `-----`.
        r"(-----BEGIN [A-Z0-9 ]{0,40}PRIVATE KEY(?: BLOCK)?-----)"
        r"(?:(?:\s|\\n){0,4}[A-Z][A-Za-z\-]{0,30}: [^\n\\]{0,256}(?:\r?\n|\\n)){0,8}"
        r"(?:[A-Za-z0-9+/=\s\\:,]|-(?!----)){1,16384}"
        r"(-----END [A-Z0-9 ]{0,40}PRIVATE KEY(?: BLOCK)?-----)?",
        _mask_pem,
    ),
    # A secret name, then = or :, then its value: export NAME="v",
    # password = 'v', x-api-key: v, passwd=v, STRIPE_KEY=v. After a QUOTED name
    # ("api_key": "v", os.environ["HF_TOKEN"] = "v") only a quoted value
    # counts: JSON holds no bare string, so a bare one there is code
    # ({"token": token_var}). The separator is checked before the name's
    # ending: most names have none.
    (
        _SECRET_NEEDLES,
        _NAME
        + r"(?=(?:"
        + _QUOTE_END
        + r")?[ \t]{0,8}[=:])"
        + _NON_CAPTURING
        + _ENDS_SECRET
        + r"|(?<=_KEY)(?=\\?[\"']|=))"  # `_mask_value` checks the `_KEY` name's case
        + _NON_CAPTURING
        + _QUOTE_END
        + _ASSIGN
        + _value("q", bare=False)
        + r"|"
        + _ASSIGN
        + _value("b")
        + r")",
        _mask_value,
    ),
    # A secret flag and its value: --password v, --hf-token "v", --api-key \<newline> v.
    (
        _SECRET_NEEDLES,
        _FLAG_START
        + r"(?=(?P<n>-?[A-Za-z0-9_.\-]{1,64}))(?P=n)"
        + _ENDS_SECRET
        + r"[ \t]+(?:\\\r?\n[ \t]*)?(?!-)"
        + _value("f"),
        _mask_value,
    ),
    # curl -u / --user user:password (the user name stays). A user that starts
    # with +, % or $ is a format: `date -u +%H:%M:%S`.
    (
        ("-u",),
        _FLAG_START + r"(?:u|-user)[ \t]+[\"']?[^\s:'\"+%$][^\s:'\"]{0,255}:(?P<v>(?:[^\s'\"\\]|\\(?![\"'])){1,256})",
        _mask_value,
    ),
    # Hugging Face token
    (("hf_",), r"(hf_)(?<![A-Za-z0-9_]hf_)[A-Za-z0-9]{30,}", r"\1" + _MARK),
    # AWS access key id
    (("akia", "asia"), r"(A[KS]IA)(?<![A-Za-z0-9]....)[A-Z0-9]{16}(?![A-Za-z0-9])", r"\1" + _MARK),
    # Slack tokens and app tokens
    (("xox", "xapp-"), r"(x(?:ox[abposr]|app)-)(?<![A-Za-z0-9].....)[A-Za-z0-9\-]{10,}", r"\1" + _MARK),
    # JWT: header.payload.signature, the header base64url JSON (`eyJ`)
    (
        ("eyj",),
        r"(eyJ)(?<![A-Za-z0-9_\-]eyJ)[A-Za-z0-9_\-]{8,4096}"
        r"\.[A-Za-z0-9_\-]{8,8192}\.[A-Za-z0-9_\-]{16,4096}",
        r"\1" + _MARK,
    ),
)

_ALL_REDACT_PATTERNS = _REDACT_PATTERNS + _REDACT_PATTERNS_ARBOR


_COMPILED: dict[str, re.Pattern[str]] = {}


def _compiled(pattern: str) -> "re.Pattern[str]":
    compiled = _COMPILED.get(pattern)
    if compiled is None:
        compiled = _COMPILED[pattern] = re.compile(pattern)
    return compiled


def _apply_rules(rules: tuple, text: str, lower: str) -> str:
    for needles, pattern, repl in rules:
        if any(needle in lower for needle in needles):
            text = _compiled(pattern).sub(repl, text)
    return text


def redact(text: str) -> str:
    """Strip recognizable secret *values* from ``text`` before it hits disk.

    Pattern-based, so it finds only the shapes it knows and can miss others
    (a secret under an unusual name, in prose, or split across lines). It
    replaces the value with ``[REDACTED]`` and keeps the label or prefix, so a
    redacted line still reads sensibly. It is idempotent on the shapes below. It
    redacts:

    * ``Bearer``, ``Basic``, ``Token``, ``Negotiate`` and ``NTLM`` credentials
      after ``Authorization``, and ``Bearer <token>`` anywhere;
    * provider keys by prefix: ``sk-``/``ak-``/``pk-``, GitHub ``gh?_`` and
      ``github_pat_``, Hugging Face ``hf_``, AWS ``AKIA``/``ASIA`` key ids,
      Slack ``xox?-``/``xapp-``; JWTs; PEM private-key blocks;
    * the value after a secret name and ``=`` or ``:``, quoted or not:
      a name holding API_KEY, TOKEN, SECRET, PASSWORD, AUTH or CREDENTIAL
      (Hyperloom's rule, which also takes ``tokenizer: x``), or a name
      whose last word is in ``_SECRET_WORDS`` (``passwd``, ``private_key``,
      ``x-api-key``, ``os.environ["HF_TOKEN"]``), or an upper-case
      environment name ending in ``_KEY`` (``STRIPE_KEY``);
    * the value after a secret flag (``--password v``, ``--hf-token v``);
    * the password of ``curl -u user:pass`` and of ``scheme://user:pass@``
      (also with an empty user);
    * the gateway subscription header, also as a JSON key.

    Bare numbers, booleans and placeholders under a secret name are kept.
    Where the line is drawn, and why, is in the comment above ``_MARK``.
    """
    if not text:
        return text
    # A replacement can remove a needle but never adds one, so one lower-cased
    # copy of the input gates every rule.
    lower = text.lower()
    out = _apply_rules(_ARBOR_RULES_FIRST, text, lower)
    for pattern, repl in _ALL_REDACT_PATTERNS:
        out = pattern.sub(repl, out)
    return _apply_rules(_ARBOR_RULES, out, lower)


def _mask_all(obj: Any, name: str = "") -> Any:
    """Every string inside ``obj`` replaced, unless it is a kept value (as a
    quoted one: a string of digits under a secret name is replaced)."""
    if isinstance(obj, str):
        # a kept value still goes through the text rules (a Bearer or sk- value inside it)
        return redact(obj) if _keep(obj, quoted=True) or _token_text(name, obj) else _MARK
    if isinstance(obj, dict):
        return {k: _mask_all(v, name) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_mask_all(v, name) for v in obj]
    return obj


def _secret_name(name: Any) -> bool:
    if not isinstance(name, str) or len(name) > 256:
        return False
    lower = name.lower()
    if not any(n in lower for n in _SECRET_NEEDLES) or _compiled(_NOT_SECRET_NAME).search(name):
        return False
    return _compiled(_SECRET_NAME).search(name) is not None or _compiled(_ENV_KEY).fullmatch(name) is not None


def _field(obj: dict, name: str) -> Any:
    """The key of ``obj`` that is ``name`` in any case (``Value``, ``VALUE``), or None."""
    return next((k for k in obj if isinstance(k, str) and k.lower() == name), None)


def redact_obj(obj: Any) -> Any:
    """Recursively redact a JSON-shaped value.

    Every string goes through :func:`redact`. In addition, by structure:

    * a dict entry whose key is a secret name (``{"token": ...}``,
      ``{"Ocp-Apim-Subscription-Key": ...}``, ``{"STRIPE_KEY": ...}``) has
      every string under it replaced (a short or spaced text token under a
      ``*token`` key goes through :func:`redact` instead); numbers and
      booleans stay;
    * ``{"name": "<secret name>", "value": ...}`` (a Kubernetes or Docker env
      entry; any case of ``name``, ``key``, ``value``) has its value replaced;
    * in a list, the item after a secret flag (``["--token", "v"]``) is
      replaced, and the password after ``-u``/``--user`` ``user:pass``.
    """
    if isinstance(obj, str):
        return redact(obj)
    if isinstance(obj, dict):
        out = {k: _mask_all(v, k) if _secret_name(k) else redact_obj(v) for k, v in obj.items()}
        value = _field(out, "value")
        if value is not None:
            label = _field(out, "name") or _field(out, "key")
            if label is not None and _secret_name(out[label]):
                out[value] = _mask_all(out[value], out[label])
        return out
    if isinstance(obj, list):
        return _mask_after_flags([redact_obj(v) for v in obj])
    return obj


def _mask_after_flags(out: list) -> list:
    """:func:`redact_obj`'s rule for a list whose items are redacted: the item after a secret flag, and the
    password after a user flag. It walks no value, so a level of nesting stays one frame of ``redact_obj``."""
    for i in range(len(out) - 1):
        flag, value = out[i], out[i + 1]
        # A value that starts with "-" is the next flag: the secret flag was a switch.
        if not (isinstance(flag, str) and isinstance(value, str) and flag[:1] == "-" and value[:1] != "-"):
            continue
        if len(flag) <= 64 and _secret_name(flag):
            out[i + 1] = _mask_all(value, flag)
        elif flag in _USER_FLAGS and value[:1] not in ("+", "%", "$"):
            user, sep, password = value.partition(":")
            if sep and not _keep(password):
                out[i + 1] = f"{user}:{_MARK}"
    return out


# ---------------------------------------------------------------------------
# Bounding
# ---------------------------------------------------------------------------


def clip(text: str, limit: int = MAX_FIELD_BYTES) -> tuple[str, int]:
    """Head/tail clip ``text`` to ``limit`` bytes.

    Returns the clipped text and the number of bytes dropped (0 when it fit).
    Both ends are kept because a failing command's cause is usually at the top
    and its verdict at the bottom.
    """
    raw = text.encode(_UTF8, "replace")
    if len(raw) <= limit:
        return text, 0
    half = limit // 2
    head = raw[:half].decode(_UTF8, "ignore")
    tail = raw[-half:].decode(_UTF8, "ignore")
    dropped = len(raw) - len(head.encode()) - len(tail.encode())
    return f"{head}\n\n... [{dropped} bytes clipped] ...\n\n{tail}", dropped


def clip_obj(obj: Any, limit: int = MAX_FIELD_BYTES) -> Any:
    """Clip every string inside a JSON-shaped value, recording drops."""
    if isinstance(obj, str):
        clipped, dropped = clip(obj, limit)
        return clipped if not dropped else clipped
    if isinstance(obj, dict):
        return {k: clip_obj(v, limit) for k, v in obj.items()}
    if isinstance(obj, list):
        return [clip_obj(v, limit) for v in obj]
    return obj


# ---------------------------------------------------------------------------
# Time / identity helpers
# ---------------------------------------------------------------------------


def now_iso() -> str:
    """UTC, ISO-8601, microseconds + ``+00:00`` — matches Hyperloom's now_iso."""
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def digest(obj: Any) -> str:
    """Stable short hash of a JSON-shaped value, for dedup and change identity."""
    import hashlib  # off the hook path; see the import budget note at the top

    try:
        blob = json.dumps(obj, sort_keys=True, default=str)
    except (TypeError, ValueError, RecursionError):  # keys that do not sort, a cycle, or nesting too deep
        blob = repr(obj)
    return hashlib.sha256(blob.encode(_UTF8, "replace")).hexdigest()[:16]


def arbor_repo_sha(repo: Path | None = None) -> str:
    """HEAD sha of the Arbor checkout, or ``"unknown"``.

    Recorded per session because the prompt text in the ``.md`` commands *is*
    the thing under evaluation — a trajectory is only comparable to another
    when you know which revision of the instructions produced it.
    """
    import subprocess  # off the hook path; see the import budget note at the top

    repo = repo or Path(__file__).resolve().parent.parent
    try:
        out = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if out.returncode == 0:
            return out.stdout.strip()
    except (OSError, subprocess.SubprocessError, ValueError):  # no git, a timeout, or output that is not text
        pass
    return _UNKNOWN


# ---------------------------------------------------------------------------
# Path resolution
# ---------------------------------------------------------------------------


def _host_writable(path: Path, *, probe: bool = True) -> bool:
    """Whether the host process can create ``path``.

    Load-bearing: config.json points ``session_root`` at a *container* path
    (/workspace/...) while hooks run on the host, whereas other campaign configs
    point it at a host path. bench.py:_read_output copes
    with the same ambiguity via a docker-cp fallback; this is that pattern.

    ``probe=False`` accepts an existing directory without the create/unlink
    round trip. Hooks take that path: the question is settled once, when the
    session opens, and re-answering it on every tool call would spend three
    syscalls apiece to learn what has not changed.
    """
    try:
        if not probe and path.is_dir():
            return True
        path.mkdir(parents=True, exist_ok=True)
        marker = path / ".arbor_write_probe"
        marker.write_text("", encoding=_UTF8)
        marker.unlink()
        return True
    except _FILE_ERRORS:
        return False


#: A Claude session id is a UUID. Anything else became a directory name under
#: ~/.arbor/trajectories/ unchallenged — a stray test left one literally called
#: ``s``. Validate before turning caller-supplied text into a path.
_SESSION_ID_RE = re.compile(r"^[0-9a-fA-F-]{8,64}$")


def _safe_session_id(session_id: str | None) -> str:
    """Return a session id usable as a path component, or ``unknown``."""
    if session_id and _SESSION_ID_RE.match(session_id):
        return session_id
    return _UNKNOWN


def read_pointer() -> dict[str, Any]:
    """Read the current-session pointer, or ``{}`` when absent/unreadable."""
    try:
        return json.loads(POINTER_PATH.read_text(encoding=_UTF8))
    except _UNREADABLE:
        return {}


def resolve_trace_dir(claude_session_id: str = _UNKNOWN) -> Path:
    """Locate the directory this process should append to.

    Order: explicit env override, then the pointer written by
    ``mark session-start``, then a fallback under ``~/.arbor/trajectories``.
    The fallback is never an error — a trajectory filed under the Claude
    session id is recoverable, a dropped one is not.
    """
    override = os.environ.get("ARBOR_SESSION_DIR")
    if override:
        candidate = Path(override) / _REPORTS_DIR / _TRACE_DIR
        if _host_writable(candidate, probe=False):
            return candidate

    ptr = read_pointer()
    # The pointer already records where `mark session-start` landed, including the case where it had to fall back.
    # Trusting it keeps the hook path at one stat() instead of re-deciding the container-vs-host question every call.

    # But only on the host that wrote it. A finished Slurm job leaves a pointer naming a released compute node's /tmp;
    # on the login node that path does not exist, and the old code would happily *create* it and file unrelated sessions
    # there. A pointer from another machine is stale by construction.
    # A missing host counts as untrusted, not as trusted. Pointers written before this field existed are exactly the
    # stale ones left behind by finished jobs, so treating absence as "probably fine" would leave the bug in place for
    # the only case that actually occurs.
    if ptr and ptr.get("host") != os.uname().nodename:
        ptr = {}
    trace_dir = ptr.get("trace_dir")
    if trace_dir and Path(trace_dir).is_dir():
        return Path(trace_dir)

    session_dir = ptr.get("session_dir")
    if session_dir:
        candidate = Path(session_dir) / _REPORTS_DIR / _TRACE_DIR
        if _host_writable(candidate, probe=False):
            return candidate

    fallback = FALLBACK_ROOT / _safe_session_id(claude_session_id) / _REPORTS_DIR / _TRACE_DIR
    # Same reasoning as _host_writable(probe=False): after the first event of a
    # session the directory exists, and paying a mkdir on every subsequent hook
    # buys nothing. append_jsonl creates parents anyway if this is skipped.
    if not fallback.is_dir():
        try:
            fallback.mkdir(parents=True, exist_ok=True)
        except OSError:  # append_jsonl makes the folder, or drops the event
            pass
    return fallback


# ---------------------------------------------------------------------------
# Append-only I/O
# ---------------------------------------------------------------------------


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    """Append one JSON row under an exclusive lock. Never raises.

    The lock is not decorative: the escalation cycle in hyperloom-optimize.md
    dispatches three subagents in a single message, so their hooks fire
    concurrently against this file, and rows longer than PIPE_BUF would
    interleave without it.
    """
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and path.stat().st_size > MAX_EVENTS_BYTES:
            path.rename(path.with_suffix(path.suffix + f".{int(datetime.now(timezone.utc).timestamp())}"))
        line = json.dumps(row, default=str, ensure_ascii=False) + "\n"
        with open(path, "a", encoding=_UTF8) as fh:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            try:
                fh.write(line)
                fh.flush()
            finally:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
    except Exception:  # best-effort by contract: a trace line is never worth a failed run
        _logger.debug("a trace row was not appended", exc_info=True)


def update_json(path: Path, mutate) -> None:
    """Read-modify-write a JSON file under an exclusive lock. Never raises."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a+", encoding=_UTF8) as fh:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            try:
                fh.seek(0)
                raw = fh.read().strip()
                data = json.loads(raw) if raw else {}
                data = mutate(data)
                fh.seek(0)
                fh.truncate()
                fh.write(json.dumps(data, indent=2, default=str, ensure_ascii=False))
                fh.flush()
            finally:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
    except Exception:  # never raises, by contract: its caller is a hook or a mark
        _logger.debug("a JSON file was not updated", exc_info=True)


# ---------------------------------------------------------------------------
# Hook handling
# ---------------------------------------------------------------------------

#: Claude Code hook payload fields, confirmed by probing the installed CLI
#: (2.1.235) rather than assumed. PreToolUse and PostToolUse both carry
#: ``tool_use_id``, and PostToolUse carries ``duration_ms`` — which is why the
#: transcript join is exact and timings need no reconstruction.
_HOOK_EVENT_MAP = {
    "SessionStart": "session_start",
    "UserPromptSubmit": "user_prompt",
    "PreToolUse": "tool_call",
    "PostToolUse": "tool_result",
    "SubagentStop": "subagent_stop",
    "Stop": "turn_end",
    "SessionEnd": "session_end",
    "PreCompact": "compact",
}


def handle_hook(payload: dict[str, Any]) -> None:
    """Translate one hook payload into an ``events.jsonl`` row."""
    hook_name = payload.get("hook_event_name", _UNKNOWN)
    session_id = payload.get("session_id", _UNKNOWN)
    trace_dir = resolve_trace_dir(session_id)

    row: dict[str, Any] = {
        "ts": now_iso(),
        "event": _HOOK_EVENT_MAP.get(hook_name, hook_name.lower()),
        "hook_event_name": hook_name,
        "claude_session_id": session_id,
        "prompt_id": payload.get("prompt_id"),
        "cwd": payload.get("cwd"),
        "permission_mode": payload.get("permission_mode"),
        "effort": payload.get("effort"),
    }

    if hook_name in ("PreToolUse", _POST_TOOL_USE):
        row["tool_use_id"] = payload.get("tool_use_id")
        row["tool_name"] = payload.get("tool_name")
        # No digest here: collect.py computes it from the transcript's copy of
        # the same input, so hashing on the hook path would buy nothing and cost
        # a hashlib import on every tool call.
        row["tool_input"] = clip_obj(redact_obj(payload.get("tool_input")))
    if hook_name == _POST_TOOL_USE:
        row["tool_response"] = clip_obj(redact_obj(payload.get("tool_response")))
        row["duration_ms"] = payload.get("duration_ms")
    if hook_name == "UserPromptSubmit":
        row["prompt"] = clip(redact(str(payload.get("prompt") or "")))[0]
    if hook_name == "SessionStart":
        row["source"] = payload.get("source")

    append_jsonl(trace_dir / _EVENTS_FILE, row)

    # Every session that touches this Arbor run gets recorded, because a
    # /loop run spans restarts and each restart opens a new transcript file.
    # Without the full list, collect.py can only see the last leg.
    if hook_name in ("SessionStart", _POST_TOOL_USE):
        _register_session(trace_dir, session_id, payload.get("transcript_path"))


def _register_session(trace_dir: Path, session_id: str, transcript_path: str | None) -> None:
    """Add this Claude session + transcript to meta.json's stitch list."""
    if not session_id or session_id == _UNKNOWN:
        return

    def mutate(data: dict[str, Any]) -> dict[str, Any]:
        sessions = data.setdefault("claude_sessions", [])
        for entry in sessions:
            if entry.get("session_id") == session_id:
                if transcript_path and not entry.get("transcript_path"):
                    entry["transcript_path"] = transcript_path
                entry["last_seen"] = now_iso()
                return data
        sessions.append(
            {
                "session_id": session_id,
                "transcript_path": transcript_path,
                "first_seen": now_iso(),
                "last_seen": now_iso(),
            }
        )
        return data

    update_json(trace_dir / "meta.json", mutate)


# ---------------------------------------------------------------------------
# Marks
# ---------------------------------------------------------------------------


def handle_mark(args) -> None:
    """Record one semantic anchor from a slash command."""
    if args.kind == "session-start":
        _mark_session_start(args)
        return

    trace_dir = resolve_trace_dir(os.environ.get("CLAUDE_SESSION_ID", _UNKNOWN))
    row: dict[str, Any] = {
        "ts": now_iso(),
        "event": "mark",
        "kind": args.kind,
        "iteration": args.iter,
    }
    if args.kind == "branch":
        row.update(
            {
                "branch_id": args.branch_id,
                "tier": args.tier,
                "hypothesis": redact(args.hypothesis or ""),
            }
        )
    elif args.kind == "gate":
        decision = (args.decision or "").upper()
        row.update(
            {
                "decision": decision if decision in VALID_DECISIONS else f"INVALID:{decision}",
                "tput": args.tput,
                "delta_pct": args.delta_pct,
                "correctness": args.correctness,
                "change": redact(args.change or ""),
            }
        )
    elif args.kind == "escalation":
        row["null_streak"] = args.null_streak
    elif args.kind == "note":
        row["text"] = redact(args.text or "")

    append_jsonl(trace_dir / _EVENTS_FILE, row)
    print(f"[arbor-trace] mark {args.kind} recorded -> {trace_dir}")


def _append_lines(dest: Path, rows: list[str]) -> None:
    """Append ``rows`` to ``dest``, a line each, under an exclusive lock."""
    with open(dest, "a", encoding=_UTF8) as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            for line in rows:
                fh.write(line + "\n")
            fh.flush()
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def _migrate_fallback_events(trace_dir: Path) -> int:
    """Fold events written before the pointer existed into the session.

    Hooks start firing at ``SessionStart``, which is necessarily before the
    agent can run ``mark session-start``. Those early rows land under
    ``~/.arbor/trajectories/<session_id>/`` and used to stay there, leaving the
    orchestrator's first steps without their timing and permission mode. Moving
    them at open time closes the window.
    """
    moved = 0
    try:
        if not FALLBACK_ROOT.is_dir():
            return 0
        for src in FALLBACK_ROOT.glob("*/reports/trace/events.jsonl"):
            try:
                rows = [line for line in src.read_text(encoding=_UTF8).splitlines() if line.strip()]
            except _FILE_ERRORS:
                continue
            if not rows:
                continue
            _append_lines(trace_dir / _EVENTS_FILE, rows)
            moved += len(rows)
            # Rename rather than delete: if the migration was wrong, the
            # evidence is still on disk.
            src.rename(src.with_suffix(".jsonl.migrated"))
    except _FILE_ERRORS:
        return moved
    return moved


def _mark_session_start(args) -> None:
    """Open a session: write the pointer, then seed meta.json.

    The pointer is what lets passive hooks find a session directory whose name
    is only decided at run time, so this mark is the one that must not be
    skipped — the other three degrade fidelity, this one decides whether the
    trajectory lands next to the session artifacts or in the fallback.
    """
    session_dir = Path(args.session_dir).resolve()
    trace_dir = session_dir / _REPORTS_DIR / _TRACE_DIR
    writable = _host_writable(trace_dir)
    if not writable:
        trace_dir = FALLBACK_ROOT / session_dir.name / _REPORTS_DIR / _TRACE_DIR
        trace_dir.mkdir(parents=True, exist_ok=True)

    try:
        POINTER_PATH.parent.mkdir(parents=True, exist_ok=True)
        POINTER_PATH.write_text(
            json.dumps(
                {
                    "session_dir": str(session_dir if writable else trace_dir.parent.parent),
                    "trace_dir": str(trace_dir),
                    "started": now_iso(),
                    "config_path": args.config,
                    # Read back by resolve_trace_dir; a pointer written elsewhere
                    # must not steer hooks on this machine.
                    "host": os.uname().nodename,
                },
                indent=2,
            ),
            encoding=_UTF8,
        )
    except _FILE_ERRORS:  # without the pointer the hooks record in the fallback folder
        pass

    config: dict[str, Any] = {}
    if args.config:
        try:
            config = json.loads(Path(args.config).read_text(encoding=_UTF8))
        except _UNREADABLE:
            config = {"_error": f"could not read {args.config}"}

    def mutate(data: dict[str, Any]) -> dict[str, Any]:
        data.setdefault("arbor_session_dir", str(session_dir))
        data.setdefault("started", now_iso())
        data["arbor_git_sha"] = arbor_repo_sha()
        data["config"] = redact_obj(config)
        data["host"] = os.uname().nodename
        data["claude_version"] = os.environ.get("CLAUDE_CODE_VERSION", "")
        data["model"] = os.environ.get("ANTHROPIC_MODEL", "")
        data["host_writable_session_root"] = writable
        data.setdefault("claude_sessions", [])
        # Recorded because it is a property of the MODEL, not of the run or the
        # collector: some models return no reasoning text on any capture route
        # while still billing the tokens.
        data["thinking_capture"] = "withheld-by-model"
        return data

    update_json(trace_dir / "meta.json", mutate)

    migrated = _migrate_fallback_events(trace_dir)
    if migrated:
        print(f"[arbor-trace] migrated {migrated} pre-pointer event(s) from the fallback")

    print(f"[arbor-trace] session opened -> {trace_dir}")
    if not writable:
        print(
            f"[arbor-trace] NOTE: {session_dir} is not host-writable "
            f"(likely a container path); tracing to {trace_dir} instead."
        )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _run_hook_fast() -> int:
    """The hook path, with no argparse.

    Called before ``main`` builds a parser, because argparse costs milliseconds to
    import and the hook runs twice per tool call for the entire session.
    """
    try:
        raw = sys.stdin.read()
        handle_hook(json.loads(raw) if raw.strip() else {})
    except Exception:  # contract: a hook never fails the run
        _logger.debug("the hook's event was not handled", exc_info=True)
    return 0


def build_parser():
    """The command line: ``hook``, ``mark``, ``collect`` and ``where``. Its own function so a test can parse the
    harness's mark calls (arbor/cli/iterate.py, best-effort: one that does not parse fails silently) with it."""
    import argparse

    parser = argparse.ArgumentParser(prog="arbor_trace", description=__doc__)
    sub = parser.add_subparsers(dest="cmd")

    sub.add_parser(_CMD_HOOK, help="Read a Claude Code hook payload on stdin and record it")

    m = sub.add_parser(_CMD_MARK, help="Record a semantic anchor (the harness's, at init, branch, gate and escalation)")
    m.add_argument("kind", choices=sorted(VALID_MARK_KINDS))
    m.add_argument("--session-dir", help="Arbor session directory (session-start only)")
    m.add_argument("--config", help="Path to config.json (session-start only)")
    m.add_argument("--iter", type=int, default=None)
    m.add_argument("--branch-id")
    m.add_argument("--tier", choices=["config", "framework", "kernel", "feature"])
    m.add_argument("--hypothesis")
    m.add_argument("--decision", help="KEEP or REVERT")
    # The gated metric's value, recorded as "tput" (the reports read that key). The harness spells it
    # --metric-value: the metric need not be a throughput.
    m.add_argument("--tput", "--metric-value", dest="tput", type=float)
    m.add_argument("--delta-pct", type=float)
    m.add_argument("--correctness", choices=["pass", "fail"])
    m.add_argument("--change", help="Short description of the change gated")
    m.add_argument("--null-streak", type=int)
    m.add_argument("--text")

    c = sub.add_parser(
        "collect",
        help="Assemble + render + score a session (collect, render, report in one call)",
    )
    c.add_argument("--session-dir", required=True)
    c.add_argument(
        "--transcript",
        action="append",
        default=None,
        help="Explicit transcript JSONL; repeatable. Enables collecting a "
        "session recorded before tracing was installed.",
    )
    c.add_argument("--compact", action="store_true", help="Clip large tool outputs in SESSION_LOG.md")

    sub.add_parser("where", help="Print the resolved trace directory and exit")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.cmd == _CMD_HOOK:
        return _run_hook_fast()

    if args.cmd == _CMD_MARK:
        try:
            handle_mark(args)
        except Exception as exc:  # marks are user-invoked, so say something
            _logger.debug("a mark was not recorded", exc_info=True)
            # The error's type, never its words: they can quote what a turn wrote before it was redacted.
            print(f"[arbor-trace] mark failed (continuing): {type(exc).__name__}", file=sys.stderr)
        return 0

    if args.cmd == "collect":
        # Imported here, not at module scope: `hook` runs on every tool call and
        # must not pay for the analysis modules it never touches.
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from collect import collect as _collect
        from render import render as _render
        from report import render_report as _report

        session_dir = Path(args.session_dir).resolve()
        summary = _collect(session_dir, args.transcript)
        log = _render(session_dir, compact=args.compact)
        rep = _report(session_dir)
        print(
            f"[arbor-trace] {summary['steps']} steps, "
            f"{summary['tool_calls']} tool calls, "
            f"{summary['gates']} gates, "
            f"iterations {summary['iterations'] or '—'}"
        )
        print(f"[arbor-trace] log    {log}")
        print(f"[arbor-trace] report {rep}")
        return 0

    if args.cmd == "where":
        print(resolve_trace_dir())
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    # Hook dispatch bypasses main() entirely so the hot path never constructs an
    # argument parser it does not need.
    if len(sys.argv) == 2 and sys.argv[1] == _CMD_HOOK:
        sys.exit(_run_hook_fast())
    sys.exit(main())
