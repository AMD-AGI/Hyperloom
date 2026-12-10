# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Server argv as text: JSON-preserving tokenization, flag lookup and grouping, JSON normalization, removal, and
whether a change keeps the flags a launch pins."""

from __future__ import annotations

import json
import re
import shlex
from collections.abc import Callable, Collection, Iterable, Sequence
from dataclasses import dataclass
from typing import Any, TypeVar

from hyperloom_common.coerce import to_str_list


def _unwrap_one_pair(s: str) -> str:
    """Strip one balanced pair of outer shell quotes from *s* when safe to do so."""
    if len(s) >= 2 and s[0] == s[-1] and s[0] in "\"'":
        inner = s[1:-1]
        if inner and not inner.startswith(("{", "[")) and s[0] not in inner and not any(ch.isspace() for ch in inner):
            return inner
    return s


def _unwrap_shell_quotes(token: str) -> str:
    """Drop one balanced pair of shell quotes from a token produced by shlex."""
    if token.startswith("-") and "=" in token:
        flag, _, value = token.partition("=")
        unwrapped = _unwrap_one_pair(value)
        return f"{flag}={unwrapped}" if unwrapped != value else token
    return _unwrap_one_pair(token)


def split_args_preserving_json(text: str) -> list[str] | None:
    """Tokenize a server-arg string WITHOUT stripping JSON's inner double quotes."""
    try:
        tokens = shlex.split(reserialize_json_blobs(text), posix=False)
    except ValueError:
        return None
    return [_unwrap_shell_quotes(tok) for tok in tokens]


def parse_removal_specs(remove_args: Any) -> list[tuple[str, str | None]]:
    """Parse removal specs into ``(flag, value)`` pairs, in the order they are written.

    One entry may name several options (``"--a --b"``), and a removal may be scoped to a value
    (``"--a 8"``, ``"--a=8"``); a bare flag parses as ``(flag, None)`` and drops every copy of it.
    """
    parsed: list[tuple[str, str | None]] = []
    for spec in to_str_list(remove_args):
        spec_tokens = split_args_preserving_json(spec)
        if spec_tokens is None:
            spec_tokens = spec.split()
        i = 0
        while i < len(spec_tokens):
            tok = spec_tokens[i]
            if not is_flag(tok):
                i += 1
                continue
            if "=" in tok:
                flag, _, value = tok.partition("=")
                parsed.append((flag, value))
                i += 1
            elif i + 1 < len(spec_tokens) and is_flag_value(tok, spec_tokens[i + 1]):
                parsed.append((tok, spec_tokens[i + 1]))
                i += 2
            else:
                parsed.append((tok, None))
                i += 1
    return parsed


def removal_option_names(remove_args: Any) -> list[str]:
    """The bare option names a removal spec names, in order, each one once, spelled as the server spells them.

    Only for a consumer whose contract is option names, such as an AgentX point's ``launch_overrides.remove_args``:
    the value a spec is scoped to is dropped here, so this must not stand in for a removal composed against
    args we build ourselves -- ``remove_server_args`` keeps the scope there.
    """
    names: list[str] = []
    for flag, _value in parse_removal_specs(remove_args):
        if flag not in names:
            names.append(flag)
    return names


def _removed_token_count(tokens: list[str], index: int, removals: set[tuple[str, str | None]]) -> int:
    """Count the tokens at *index* that *removals* deletes; 0 when the token survives.

    A flag removed by name goes with every value after it, as the launch composer groups them (``--cuda-graph-bs 1 2 4``);
    one removed with a value goes only where that value follows it.
    """
    tok = tokens[index]
    if not is_flag(tok):
        return 0
    flag, sep, value = tok.partition("=")
    drops_flag = (flag, None) in removals
    if sep and (drops_flag or (flag, value) in removals):
        return 1
    if drops_flag:
        end = index + 1
        while end < len(tokens) and is_flag_value(flag, tokens[end]):
            end += 1
        return end - index
    if index + 1 < len(tokens) and (flag, tokens[index + 1]) in removals:
        return 2
    return 0


def remove_server_args(server_args: str | None, remove_args: Any) -> str:
    """Remove flag specs from a server-arg string."""
    # Normalized up front as well as inside the tokenizer, so the nothing-to-remove early return below hands back the
    # same shape a caller with a non-empty denylist would get.
    args = reserialize_json_blobs(str(server_args or "").strip())
    removes = to_str_list(remove_args)
    if not args or not removes:
        return args
    # Non-POSIX split plus the wrapper strip: a plain operand written as ``--tool-call-parser 'kimi_k3'`` -- or
    # ``--tool-call-parser='kimi_k3'`` -- must not keep its quotes, because EXTRA_*_ARGS travel unquoted and
    # they would reach argv literally. _unwrap_shell_quotes only touches whitespace-free content, and on a
    # leading-dash token only the value side of the first ``=``, so a JSON blob (starts with ``{``/``[``) is never
    # affected and token boundaries cannot shift.
    tokens = split_args_preserving_json(args)
    if tokens is None:
        return args

    removals: set[tuple[str, str | None]] = set(parse_removal_specs(removes))

    out: list[str] = []
    i = 0
    while i < len(tokens):
        dropped = _removed_token_count(tokens, i, removals)
        if dropped:
            i += dropped
            continue
        out.append(tokens[i])
        i += 1
    # No re-serialisation on the way out: the tokens are already JSON-compacted and the non-POSIX split kept each one
    # byte-for-byte, so re-joining the survivors cannot corrupt a sibling flag.
    return " ".join(out)


# A JSON "bareword": an identifier-like token that appears where a double-quoted JSON key or string value should be
# (letters/digits/underscore plus the ``.``, ``/``, ``-`` common in model ids and paths). It may start with ``/`` so an
# absolute path value (a spec-decode draft ``model``) is quoted too; a bare number never matches and stays numeric.
_JSON_BAREWORD = r"[+-]?[A-Za-z_/][A-Za-z0-9_./-]*"
_UNQUOTED_KEY_RE = re.compile(r"([{,]\s*)(" + _JSON_BAREWORD + r")(\s*:)")
_UNQUOTED_VALUE_RE = re.compile(r"([:\[,]\s*)(" + _JSON_BAREWORD + r")")


def _repair_unquoted_json(blob: str) -> str | None:
    """Best-effort repair of a JSON blob whose double quotes were stripped."""

    def _quote_value(m: "re.Match[str]") -> str:
        prefix, word = m.group(1), m.group(2)
        if word in ("true", "false", "null"):
            return m.group(0)  # JSON literals stay unquoted
        return f'{prefix}"{word}"'

    # Keys first (so a re-quoted key is not re-matched as a value), then values.
    candidate = _UNQUOTED_KEY_RE.sub(r'\1"\2"\3', blob)
    candidate = _UNQUOTED_VALUE_RE.sub(_quote_value, candidate)
    try:
        return json.dumps(json.loads(candidate), separators=(",", ":"))
    except ValueError:
        return None


def compact_json_server_args(server_args: str | None) -> str:
    """Normalize JSON-valued server args for unquoted EXTRA_*_ARGS transport."""
    args = str(server_args or "").strip()
    if not args or ("{" not in args and "[" not in args):
        return args
    return reserialize_json_blobs(args)


def _json_blob_end(args: str, start: int) -> int:
    """Offset just past the close balancing the bracket at *start*, or ``len(args)`` when it never balances."""
    depth = 0
    in_str = False
    esc = False
    j = start
    n = len(args)
    while j < n:
        c = args[j]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
        elif c == '"':
            in_str = True
        elif c in "{[":
            depth += 1
        elif c in "}]":
            depth -= 1
            if depth == 0:
                return j + 1
        j += 1
    return n


def reserialize_json_blobs(args: str) -> str:
    """Normalize every JSON object/array while preserving invalid substrings."""
    if "{" not in args and "[" not in args:
        return args
    out: list[str] = []
    i = 0
    n = len(args)
    while i < n:
        if args[i] not in "{[":
            out.append(args[i])
            i += 1
            continue
        j = _json_blob_end(args, i)
        # A prior shlex.join can wrap a JSON token in shell single quotes.
        single_quote_wrapped = bool(
            i > 0 and args[i - 1] == "'" and out and out[-1] == "'" and j < n and args[j] == "'"
        )
        blob = args[i:j]
        try:
            rendered: str | None = json.dumps(json.loads(blob), separators=(",", ":"))
        except ValueError:
            # A prior shlex round-trip can strip the JSON double quotes, leaving an unquoted-bareword object
            # (``{"m":"ngram"}`` -> ``{m:ngram}``) that vLLM's json.loads rejects at boot.
            rendered = _repair_unquoted_json(blob)
        if rendered is None:
            # Keep both wrappers when the content is not valid/repairable.
            out.append(blob)
            i = j
            continue
        if single_quote_wrapped:
            out.pop()
        out.append(rendered)
        i = j + 1 if single_quote_wrapped else j
    return "".join(out)


# Canonical flag names (as ``flag_occurrences`` spells them) for the launch settings read in more than one place.
SPECULATIVE_CONFIG_FLAG = "speculative-config"
SPECULATIVE_CONFIG_KEY_PREFIX = f"{SPECULATIVE_CONFIG_FLAG}."


def tokenize_server_args_preserving_json(
    server_args: str | None,
) -> tuple[str, list[str]] | None:
    """Tokenize server args without stripping JSON's inner double quotes."""
    normalized = reserialize_json_blobs(str(server_args or "").strip())
    if not normalized:
        return "", []
    try:
        tokens = shlex.split(normalized, posix=False)
    except ValueError:
        return None
    for token in tokens:
        # A balanced JSON value must remain one token.
        depth = 0
        in_string = False
        escaped = False
        for char in token:
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
            elif char == '"':
                in_string = True
            elif char in "{[":
                depth += 1
            elif char in "}]":
                depth -= 1
        if depth != 0:
            return None
        if any(ch.isspace() for ch in token):
            return None
        # ``shlex.split(..., posix=False)`` can fracture a quoted operand with whitespace into edge-quoted pieces
        # (``"my`` / ``parser"``).
        if token.startswith(("'", '"')) or token.endswith(("'", '"')):
            return None
    return normalized, tokens


def is_flag(token: str) -> bool:
    """``token`` names a flag rather than carrying a value (``-tp`` does, ``-1`` does not)."""
    return token.startswith("-") and not token[1:2].isdigit() and token.strip("-") != ""


def is_flag_value(flag: str, token: str) -> bool:
    """Whether ``token``, following ``flag``, is its value rather than a flag of its own.

    A boolean long flag must not take the short flag after it: llama.cpp's ``--jinja -md`` keeps ``-md`` and its path.
    vLLM reads a dotted flag's next word as its value even when it begins with ``-``.
    """
    if token.startswith("--"):
        return False
    return "." in flag or not is_flag(token)


def canonical_flag_name(flag: str) -> str:
    """``flag`` with no leading dashes and underscores as dashes, a ``--`` flag in lower case: one key per option.

    A single-dash flag keeps its case, as the engines read it: llama-server's ``-c`` sets the context size and ``-C``
    the CPU mask. A name with no dash is canonical already and comes back as it is.
    """
    name = flag.lstrip("-").replace("_", "-")
    return name.lower() if flag.startswith("--") else name


# SGLang 1.0 rejects ``--disable-cuda-graph`` at argument parsing; the two flags below switch the graphs off.
SGLANG_DISABLE_GRAPH_FLAGS = ("--disable-decode-cuda-graph", "--disable-prefill-cuda-graph")
_SGLANG_LEGACY_DISABLE_GRAPH_FLAG = "--disable-cuda-graph"


def sglang_graph_disabled(flags: Iterable[str]) -> bool:
    """True when ``flags`` leave SGLang no cuda graph: the legacy flag, or both split flags."""
    names = {canonical_flag_name(flag) for flag in flags}
    if canonical_flag_name(_SGLANG_LEGACY_DISABLE_GRAPH_FLAG) in names:
        return True
    return {canonical_flag_name(flag) for flag in SGLANG_DISABLE_GRAPH_FLAGS} <= names


# SGLang 1.0 rejects ``--enable-dp-attention`` at argument parsing; DP attention is ``--attn-dp-size <n>``.
SGLANG_ATTENTION_DP_FLAGS = ("--attn-dp-size", "--attention-data-parallel-size")
DP_ATTENTION_SWITCH = "--enable-dp-attention"
_ATTENTION_DP_NAMES = frozenset(canonical_flag_name(flag) for flag in SGLANG_ATTENTION_DP_FLAGS)


def attention_dp_size(occurrences: list[tuple[str, str]]) -> int | None:
    """The attention data-parallel size ``occurrences`` set, as the last spelling gives it; ``None`` when they set none
    or a value that is no count."""
    value = last_alias_value(occurrences, _ATTENTION_DP_NAMES)
    if value is None or not value.isdigit():
        return None
    return int(value)


_PAIRED_SWITCH_PREFIXES = {"enable-": "disable-", "disable-": "enable-"}


def negation_names(name: str) -> frozenset[str]:
    """The canonical names of the other switches that set the setting the switch ``name`` sets: ``no-x`` for ``x`` and
    ``x`` for ``no-x``, and, as vLLM pairs ``--enable-x`` with ``--disable-x``, the other half of that pair with and
    without ``no-``."""
    base = name.removeprefix("no-")
    bases = {base} | {
        paired + base.removeprefix(prefix)
        for prefix, paired in _PAIRED_SWITCH_PREFIXES.items()
        if base.startswith(prefix)
    }
    return frozenset({spelled for each in bases for spelled in (each, f"no-{each}")} - {name})


def flag_occurrences(server_args: str | None) -> list[tuple[str, str]]:
    """Every flag a composed launch spells, in order, as ``(name, value)``; ``""`` for a bare flag.

    Names come back canonical (:func:`canonical_flag_name`), so the spellings the engines accept for one argparse
    destination meet in one key.
    """
    split = tokenize_server_args_preserving_json(server_args)
    return argv_flag_occurrences(split[1] if split is not None else str(server_args or "").split())


def argv_flag_occurrences(tokens: Sequence[str]) -> list[tuple[str, str]]:
    """:func:`flag_occurrences` of a launch already split into its argv."""
    occurrences: list[tuple[str, str]] = []
    for index, token in enumerate(tokens):
        if not is_flag(token):
            continue
        name, assigned, value = token.partition("=")
        if not assigned and index + 1 < len(tokens) and not is_flag(tokens[index + 1]):
            value = tokens[index + 1]
        occurrences.append((canonical_flag_name(name), value))
    return occurrences


@dataclass(frozen=True)
class OptionOccurrence:
    """One place an argv names ``option``: the ``spelling`` it wrote and the ``values`` that follow it, in order."""

    option: str
    spelling: str
    values: tuple[str, ...]

    @property
    def abbreviated(self) -> bool:
        """Whether the spelling names the option by a prefix of its name rather than by the whole name."""
        return canonical_flag_name(self.spelling) != canonical_flag_name(self.option)


def option_occurrences(words: Sequence[str], options: Collection[str]) -> list[OptionOccurrence]:
    """Each place ``words`` names one of the long ``options``, as an argparse parser that allows abbreviations reads it.

    ``_`` and ``-`` are alike and ``--option=value`` is ``--option value``; a word that is no option's whole name names,
    by prefix, every option it begins (argparse refuses one that begins several). An option's values are the words up
    to the next ``--`` word.
    """
    canonical = {canonical_flag_name(option): option for option in options}
    found: list[OptionOccurrence] = []
    named: list[tuple[str, str, list[str]]] = []
    for word in words:
        if not word.startswith("--"):
            for _, _, values in named:
                values.append(word)
            continue
        found.extend(OptionOccurrence(option, spelling, tuple(values)) for option, spelling, values in named)
        spelling, assigned, value = word.partition("=")
        name = canonical_flag_name(spelling)
        if name in canonical:
            matched = [canonical[name]]
        else:
            matched = [option for spelled, option in canonical.items() if name and spelled.startswith(name)]
        named = [(option, spelling, [value] if assigned else []) for option in matched]
    found.extend(OptionOccurrence(option, spelling, tuple(values)) for option, spelling, values in named)
    return found


def flag_groups(tokens: Iterable[str]) -> list[tuple[str, tuple[str, ...]]]:
    """``tokens`` as flag groups, in order: each flag as spelled, with the values that follow it.

    Raises:
        ValueError: When the tokens start with a value, which no flag owns.
    """
    groups: list[tuple[str, list[str]]] = []
    for token in tokens:
        if is_flag(token):
            groups.append((token, []))
        elif groups:
            groups[-1][1].append(token)
        else:
            raise ValueError(f"a launch's args must start with a flag, got {token!r}")
    return [(flag, tuple(values)) for flag, values in groups]


def last_alias_value(occurrences: list[tuple[str, str]], aliases: frozenset[str]) -> str | None:
    """The value of the last flag spelling one argparse destination -- the one the engine keeps."""
    return next((value for name, value in reversed(occurrences) if name in aliases), None)


def json_object(text: str) -> dict[str, Any]:
    """``text`` read as a JSON object, or ``{}`` when it is neither."""
    try:
        parsed = json.loads(text)
    except ValueError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def speculative_config(occurrences: list[tuple[str, str]]) -> dict[str, Any]:
    """The speculative config a launch spells, both spellings merged the way vLLM merges them.

    It arrives as a JSON object under ``--speculative-config`` and as ``--speculative-config.<key>`` flags, and the
    per-key flags win over the object.
    """
    config: dict[str, Any] = {}
    for flag, value in dict(occurrences).items():
        if flag == SPECULATIVE_CONFIG_FLAG:
            config = {**json_object(value), **config}
        elif flag.startswith(SPECULATIVE_CONFIG_KEY_PREFIX):
            config[flag.removeprefix(SPECULATIVE_CONFIG_KEY_PREFIX).replace("-", "_")] = value
    return config


def without_speculative_config(argv: Sequence[str]) -> list[str]:
    """``argv`` with every ``--speculative-config`` and ``--speculative-config.<key>`` flag and its value dropped."""
    kept: list[str] = []
    dropping = False
    for token in argv:
        if is_flag(token):
            name = canonical_flag_name(token.partition("=")[0])
            dropping = name == SPECULATIVE_CONFIG_FLAG or name.startswith(SPECULATIVE_CONFIG_KEY_PREFIX)
        if not dropping:
            kept.append(token)
    return kept


def normalize_argv(argv: Sequence[str]) -> tuple[str, ...]:
    """``argv`` as a launch identity reads it: ``--flag=value`` split in two and JSON values compacted.

    Order is kept: of two aliases of one flag, or a switch and its negation, the engine applies the last, so
    reordering would give launches that behave differently the same identity.
    """
    normalized: list[str] = []
    for token in argv:
        if is_flag(token) and "=" in token:
            flag, _, value = token.partition("=")
            normalized.extend((flag, reserialize_json_blobs(value)))
        else:
            normalized.append(reserialize_json_blobs(token))
    return tuple(normalized)


FlagGroup = tuple[str, tuple[str, ...]]
"""A flag as spelled and the values that follow it, as :func:`flag_groups` gives them."""

_ONE_LETTER_FLAG = re.compile(r"-[A-Za-z]")
_ATTACHED_NUMBER = re.compile(r"(-[A-Za-z])(\d+)")
_T = TypeVar("_T")


def pin_key(flag: str) -> str:
    """The name the pin rule reads ``flag`` by: its canonical name, but a one-letter flag as spelled, case included,
    since the servers read the case (llama-server's ``-c`` sets the context size, ``-C`` a CPU mask)."""
    return flag if _ONE_LETTER_FLAG.fullmatch(flag) else canonical_flag_name(flag)


@dataclass(frozen=True)
class PinDecision:
    """How a sequence of flag groups decides one pinned group.

    ``index`` is the position of the group that decides it, ``None`` when no group spells it; ``keeps`` says whether
    that group serves the pin as given. ``removed_under`` holds the canonical names a removal names, or a later group
    is filed under, to drop a copy of the pinned flag from a launch the way ``compose`` drops one.
    """

    index: int | None
    keeps: bool
    removed_under: frozenset[str]


def decide_pin(pin: FlagGroup, groups: Sequence[FlagGroup], aliases: Collection[Collection[str]]) -> PinDecision:
    """Which of ``groups`` decides the pinned group ``pin``, and whether it keeps it.

    Each collection in ``aliases`` holds the spellings of one option the server takes, so the pin, and each negation of
    a switch, is read under every spelling of its set (vLLM's ``-ep`` undoes ``--disable-expert-parallel``). The engine
    applies the last copy of an option, and a switch and its negations
    (:func:`negation_names`) spell one setting, so the last group naming the pin (or, for a switch, a negation) decides
    it, and keeps it only when it is one of the pin's own spellings carrying exactly the pinned values. vLLM merges a
    ``--<flag>.<key>`` group into ``--<flag>``'s JSON object over whatever the object says, so such a group anywhere
    decides a pin on ``<flag>`` and breaks it.

    The argparse servers also take an unambiguous strict prefix of a long option as that option, so a long group
    whose name abbreviates one of the pin's long, undotted spellings (or, for a switch, their negations) may set it.
    The rule cannot tell such a prefix from another option of the server that shares it, unless ``aliases`` spells
    that option, so the abbreviation never keeps the pin: carrying other values it breaks it, carrying the pinned ones
    it leaves the decision to the groups before it.

    A one-letter spelling written with a number attached (``-O3``) is that spelling carrying the number, as argparse
    and vLLM's ``-O`` read it.
    """
    flag, values = pin
    names = _PinNames.of(flag, values, aliases)
    groups = [_attached_number(group, names.known) for group in groups]
    removed_under = frozenset(map(canonical_flag_name, names.own))
    part = _last_index(groups, lambda group: names.part(group[0]))
    if part is not None:
        return PinDecision(part, False, removed_under)
    last = _last_index(groups, lambda group: names.decides(group, values))
    keeps = last is not None and pin_key(groups[last][0]) in names.own and groups[last][1] == values
    return PinDecision(last, keeps, removed_under)


def unset_pin_setter(flag: str, groups: Sequence[FlagGroup], aliases: Collection[Collection[str]]) -> int | None:
    """The position of the last of ``groups`` that may set ``flag``, a long flag pinned unset; ``None`` when none does.

    A pin unset holds no value, so every group :func:`decide_pin` reads as able to set the flag breaks it, whatever it
    carries: a spelling of the flag under ``aliases``, a negation of it as a switch, a ``--<flag>.<key>`` group, an
    abbreviation of any of them, and a one-letter spelling with a number attached.
    """
    names = _PinNames.of(flag, (), aliases)
    return _last_index([_attached_number(group, names.known) for group in groups], lambda group: names.names(group[0]))


@dataclass(frozen=True)
class _PinNames:
    """The names :func:`decide_pin` reads a pinned group under.

    ``own`` holds the keys of the pin's spellings, ``negations`` those of the other switches that set it (none for a
    pin with values), and ``known`` every spelling of the options the server is known to take, which is never an
    abbreviation: a long one by its key, a short one as spelled, since ``--ep`` is no ``-ep``. ``options`` and ``negated_options`` hold the canonical names of the long, undotted spellings among
    ``own`` and ``negations``, which an abbreviation may stand for.
    """

    own: frozenset[str]
    negations: frozenset[str]
    options: frozenset[str]
    negated_options: frozenset[str]
    known: frozenset[str]

    @classmethod
    def of(cls, flag: str, values: tuple[str, ...], aliases: Collection[Collection[str]]) -> _PinNames:
        spellings = {flag} | _spellings_of(frozenset({pin_key(flag)}), aliases)
        own = frozenset(map(pin_key, spellings))
        options = frozenset(canonical_flag_name(s) for s in spellings if s.startswith("--") and "." not in s)
        known = frozenset(pin_key(s) if s.startswith("--") else s for spelled in aliases for s in spelled)
        if values:
            return cls(own, frozenset(), options, frozenset(), known)
        negated = frozenset(name for option in options for name in negation_names(option))
        negations = frozenset(name for key in own for name in negation_names(key))
        return cls(own, negations | set(map(pin_key, _spellings_of(negations, aliases))), options, negated, known)

    def part(self, flag: str) -> bool:
        """Whether ``flag`` sets one key of the pinned flag's JSON object (``--<flag>.<key>``), abbreviated or not."""
        key = pin_key(flag)
        if key.startswith(tuple(f"{name}." for name in self.own)):
            return True
        head, dot, _ = key.partition(".")
        return bool(dot) and self._abbreviates(flag, head, self.options)

    def decides(self, group: FlagGroup, values: tuple[str, ...]) -> bool:
        """Whether ``group`` decides a pin carrying ``values``: a spelling of it or of a negation, or an abbreviation
        of a negation, or an abbreviation of the pin carrying other values."""
        flag, given = group
        key = pin_key(flag)
        if key in self.own or key in self.negations or self._abbreviates(flag, key, self.negated_options):
            return True
        return given != values and self._abbreviates(flag, key, self.options)

    def names(self, flag: str) -> bool:
        """Whether ``flag`` may set the pinned flag, whatever it carries: a spelling of it or of a negation, one key of
        its JSON object, or an abbreviation of any of them."""
        key = pin_key(flag)
        if key in self.own or key in self.negations or self.part(flag):
            return True
        return self._abbreviates(flag, key, self.options | self.negated_options)

    def _abbreviates(self, flag: str, name: str, options: frozenset[str]) -> bool:
        """Whether the long ``flag``, named ``name``, is a strict prefix of one of ``options`` and no known option."""
        unknown = flag.startswith("--") and name not in self.known
        return unknown and any(option != name and option.startswith(name) for option in options)


def _spellings_of(keys: frozenset[str], aliases: Collection[Collection[str]]) -> set[str]:
    """Every spelling of each option in ``aliases`` that one of ``keys`` spells, read by :func:`pin_key`."""
    return {spelling for spelled in aliases if keys.intersection(map(pin_key, spelled)) for spelling in spelled}


def _attached_number(group: FlagGroup, known: frozenset[str]) -> FlagGroup:
    """``group``, when it is a ``known`` one-letter spelling with a number attached (``-O3``), as that spelling
    carrying the number.

    Only a number, since the letter may begin another option of the server: llama-server's ``-ctk`` is no ``-c``.
    """
    flag, values = group
    attached = _ATTACHED_NUMBER.fullmatch(flag)
    return group if attached is None or attached[1] not in known else (attached[1], (attached[2], *values))


def _last_index(items: Sequence[_T], matches: Callable[[_T], bool]) -> int | None:
    """The position of the last of ``items`` that ``matches``; ``None`` when none does."""
    return next((index for index in reversed(range(len(items))) if matches(items[index])), None)


@dataclass(frozen=True)
class PinBreak:
    """A pin a change breaks: ``by`` is the group the change sets it with, ``None`` when it removes it. ``unset`` says
    the pin holds the flag ``pin`` names unset, which only a group that sets it breaks."""

    pin: tuple[str, ...]
    by: tuple[str, ...] | None
    unset: bool = False

    def __str__(self) -> str:
        change = f"removes {self.pin[0]}" if self.by is None else f"sets {shlex.join(self.by)}"
        return f"{shlex.join(self.pin)} is pinned{' unset' if self.unset else ''}; the change {change}"


def pin_touch(
    pinned: Sequence[str],
    unset: Sequence[str],
    added: Sequence[str],
    removed: Sequence[str],
    aliases: Collection[Collection[str]],
) -> PinBreak | None:
    """The first pin that a change breaks: a group of ``pinned`` it sets to another value, negates or removes, else a
    flag of ``unset`` (long flags pinned unset) it sets.

    ``added`` is argv the change adds and ``removed`` its removal specs; each collection in ``aliases`` holds the
    spellings of one option. :func:`decide_pin` reads the added groups, so a change that restates a pin keeps it even
    when it also removes the flag. With no added group deciding it, the change breaks the pin when it removes the
    flag, unscoped or scoped to the pinned values, or adds a group ``compose`` files under the same canonical name
    (``-C`` beside a launch's ``-c``), which drops the launch's copy. :func:`unset_pin_setter` reads the added groups
    for an unset pin, which a removal keeps.

    Raises:
        ValueError: When ``pinned`` or ``added`` starts with a value.
    """
    added_groups = flag_groups(normalize_argv(added))
    removals = [
        (canonical_flag_name(flag), None if value is None else normalize_argv((value,)))
        for flag, value in parse_removal_specs(list(removed))
    ]
    for pin in flag_groups(normalize_argv(pinned)):
        broken = _pin_break(pin, decide_pin(pin, added_groups, aliases), added_groups, removals)
        if broken is not None:
            return broken
    for flag in unset:
        index = unset_pin_setter(flag, added_groups, aliases)
        if index is not None:
            return PinBreak((flag,), (added_groups[index][0], *added_groups[index][1]), unset=True)
    return None


def _pin_break(
    pin: FlagGroup,
    decision: PinDecision,
    added: Sequence[FlagGroup],
    removals: Sequence[tuple[str, tuple[str, ...] | None]],
) -> PinBreak | None:
    """How a change breaks ``pin``, given the ``decision`` its ``added`` groups make; ``None`` when it keeps or
    leaves it. ``removals`` are its removal specs, each a canonical name and the values it is scoped to."""
    flag, values = pin
    if decision.keeps:
        return None
    index = decision.index
    if index is None:
        index = _last_index([canonical_flag_name(group[0]) for group in added], decision.removed_under.__contains__)
    if index is not None:
        return PinBreak((flag, *values), (added[index][0], *added[index][1]))
    removes = any(name in decision.removed_under and scope in (None, values) for name, scope in removals)
    return PinBreak((flag, *values), None) if removes else None


__all__ = [
    "DP_ATTENTION_SWITCH",
    "OptionOccurrence",
    "PinBreak",
    "PinDecision",
    "SGLANG_ATTENTION_DP_FLAGS",
    "SPECULATIVE_CONFIG_FLAG",
    "SPECULATIVE_CONFIG_KEY_PREFIX",
    "argv_flag_occurrences",
    "attention_dp_size",
    "canonical_flag_name",
    "compact_json_server_args",
    "decide_pin",
    "flag_groups",
    "flag_occurrences",
    "is_flag",
    "is_flag_value",
    "json_object",
    "last_alias_value",
    "negation_names",
    "normalize_argv",
    "option_occurrences",
    "parse_removal_specs",
    "pin_key",
    "pin_touch",
    "removal_option_names",
    "remove_server_args",
    "reserialize_json_blobs",
    "speculative_config",
    "split_args_preserving_json",
    "tokenize_server_args_preserving_json",
    "unset_pin_setter",
    "without_speculative_config",
]
