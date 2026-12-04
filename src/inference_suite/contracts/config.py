# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""``config.yaml`` (``inference-suite-config/1``): everything one round runs from, stored verbatim in its run_dir.

The config names its base by path and digest; :meth:`SuiteConfig.check_base` holds a loaded base to that digest and
to the config's golden use. Every value a round depends on is explicit: seeds, eval probe thresholds, deadlines.
Thresholds that judge a result stay with the caller (D2), so none is defaulted here.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from pathlib import PurePosixPath

from hyperloom_common.contract_fields import ContractFields, field_names
from hyperloom_common.gpu_telemetry import fast_interval
from inference_suite.argv import canonical_flag_name, is_flag, normalize_argv, parse_removal_specs
from inference_suite.contracts.base_launch import _ENV_NAME, _OPTION, BaseLaunch, Workload

CONFIG_SCHEMA = "inference-suite-config/1"
DEFAULT_MAX_TOKENS_CAP = 4096
DEFAULT_PRE_READY_SILENCE_SEC = 1800
#: The longest a booting server's log may stay silent while its processes keep using CPU. CPU use cannot tell a boot
#: that works without a line from a collective that spins (an RCCL busy-wait burns CPU through a deadlock), so it
#: extends the pre-ready silence limit only this far, never below that limit. The slowest healthy silent phase measured
#: is about 1600 s for a boot alone and 2000 to 2300 s for two boots sharing a host; this sits above both and still stops
#: a spin long before the boot budget.
PRE_READY_BUSY_SILENCE_SEC = 3600
#: The only client environment an AgentX round passes through, and the fast mode it must pin off.
AGENTX_CLIENT_ENV_PREFIX = "AIPERF_"
AGENTX_FAST_MODE_ENV = "AIPERF_EXPERIMENTAL_FAST"
#: The profiling window InferenceX's agentx scenario replays when the caller names none.
AGENTX_DEFAULT_DURATION_SEC = 3600

_BASE_DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
#: A scriptable parameter that reads as an acceptance threshold (``XDIT_QUALITY_LPIPS_MAX``); D2 keeps those with
#: the caller.
_THRESHOLD_NAME = re.compile(r"threshold|_(?:max|min)$", re.IGNORECASE)
_MAX_PORT = 65535


class ConfigError(ValueError):
    """A suite config or its document breaks the contract."""


_FIELDS = ContractFields(ConfigError)


class GoldenUse(str, Enum):
    APPLY = "apply"
    #: The D9 accuracy round: the base's golden layer is left out so eval scores the target model's own text.
    EXCLUDE = "exclude"


class WorkloadKind(str, Enum):
    FIXED = "fixed"
    AGENTX = "agentx"
    SCRIPTABLE = "scriptable"
    #: The MLPerf agentic harness (``utility/run_agentic.sh``) against the round's server.
    MLPERF = "mlperf"
    #: A boot-only round, or an accuracy round that runs eval and no load.
    NONE = "none"


class LifecycleMode(str, Enum):
    OWN = "own"
    BOOT = "boot"
    REUSE = "reuse"
    #: A client-only round against a server something else runs and tears down.
    EXTERNAL = "external"

    @property
    def finds_server(self) -> bool:
        """Whether the round finds its server already running, so it boots none."""
        return self in (LifecycleMode.REUSE, LifecycleMode.EXTERNAL)


class EvalTask(str, Enum):
    GSM8K = "gsm8k"


#: The modes that hand a server across rounds, so they need the directory its pidfile lives in.
_PID_DIR_MODES = frozenset({LifecycleMode.BOOT, LifecycleMode.REUSE})


def _env_names(names: object, what: str) -> tuple[str, ...]:
    names = _FIELDS.string_tuple(names, what)
    for name in names:
        _FIELDS.matching(_ENV_NAME, name, f"an environment variable name in {what}")
    _FIELDS.unique(names, what)
    return names


def _env_map(value: object, what: str) -> dict[str, str]:
    env = dict(_FIELDS.string_map(value, what))
    _env_names(tuple(env), what)
    return env


def _sorted(value: Mapping[str, object]) -> dict[str, object]:
    return dict(sorted(value.items()))


def _scalar(value: object, what: str) -> None:
    if not isinstance(value, (str, bool, int)):
        _FIELDS.number(value, what)


def _fraction(value: object, what: str) -> float:
    number = _FIELDS.number(value, what)
    if not 0 <= number <= 1:
        raise ConfigError(f"{what} must lie in [0, 1], got {value!r}")
    return number


def _positive(value: object, what: str) -> None:
    if _FIELDS.number(value, what) <= 0:
        raise ConfigError(f"{what} must be positive, got {value!r}")


@dataclass(frozen=True)
class BaseRef:
    """The frozen ``base_launch.json`` a round composes on, and the digest it must still have."""

    path: str
    digest: str

    def __post_init__(self) -> None:
        _FIELDS.text(self.path, "the base path")
        _FIELDS.matching(_BASE_DIGEST, self.digest, "the base digest")

    def to_document(self) -> dict[str, object]:
        return {"path": self.path, "digest": self.digest}

    @classmethod
    def from_document(cls, document: object) -> BaseRef:
        fields = _FIELDS.known(document, field_names(cls), "the base reference")
        return cls(fields.get("path"), fields.get("digest"))


@dataclass(frozen=True)
class LaunchDelta:
    """One layer's change to the base: flags added and removed, environment set and unset.

    ``args_remove`` holds removal specs as :func:`~inference_suite.argv.parse_removal_specs` reads them: a bare flag
    drops every copy, ``--flag value`` only the copy with that value.
    """

    args_add: tuple[str, ...] = ()
    args_remove: tuple[str, ...] = ()
    env_set: Mapping[str, str] = field(default_factory=dict)
    env_unset: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "args_add", normalize_argv(_FIELDS.string_tuple(self.args_add, "the added args")))
        for spec in _FIELDS.string_tuple(self.args_remove, "the removed args"):
            if not spec.startswith("--") or not parse_removal_specs([spec]):
                raise ConfigError(f"a removed arg must name a long flag, got {spec!r}")
        object.__setattr__(self, "env_set", _env_map(self.env_set, "the set env"))
        both = sorted(set(self.env_set) & set(_env_names(self.env_unset, "the unset env")))
        if both:
            raise ConfigError(f"a layer both sets and unsets {', '.join(both)}")

    def to_document(self) -> dict[str, object]:
        return {
            "args": {"add": list(self.args_add), "remove": list(self.args_remove)},
            "env": {"set": _sorted(self.env_set), "unset": list(self.env_unset)},
        }

    @classmethod
    def from_document(cls, document: object) -> LaunchDelta:
        fields = _FIELDS.known(document, ("args", "env"), "a launch delta")
        args = _FIELDS.known(fields.get("args", {}), ("add", "remove"), "a launch delta's args")
        env = _FIELDS.known(fields.get("env", {}), ("set", "unset"), "a launch delta's env")
        return cls(
            args_add=_FIELDS.strings(args.get("add", ()), "the added args"),
            args_remove=_FIELDS.strings(args.get("remove", ()), "the removed args"),
            env_set=env.get("set", {}),
            env_unset=_FIELDS.strings(env.get("unset", ()), "the unset env"),
        )


@dataclass(frozen=True)
class RunnerLayer:
    """The runner's own layer (D12), merged last: ``args_floor`` raises a flag's value to a floor, never lowers it."""

    env_prepend: Mapping[str, str] = field(default_factory=dict)
    env_set: Mapping[str, str] = field(default_factory=dict)
    args_floor: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "env_prepend", _env_map(self.env_prepend, "the runner's prepended env"))
        object.__setattr__(self, "env_set", _env_map(self.env_set, "the runner's set env"))
        both = sorted(set(self.env_prepend) & set(self.env_set))
        if both:
            raise ConfigError(f"the runner both prepends to and sets {', '.join(both)}")
        floors = dict(_FIELDS.mapping(self.args_floor, "the runner's arg floors"))
        for flag, floor in floors.items():
            _FIELDS.matching(_OPTION, flag, "a runner floor's flag")
            _FIELDS.number(floor, f"the floor of {flag}")
        object.__setattr__(self, "args_floor", floors)

    def to_document(self) -> dict[str, object]:
        return {
            "env_prepend": _sorted(self.env_prepend),
            "env_set": _sorted(self.env_set),
            "args_floor": _sorted(self.args_floor),
        }

    @classmethod
    def from_document(cls, document: object) -> RunnerLayer:
        fields = _FIELDS.known(document, field_names(cls), "the runner layer")
        return cls(fields.get("env_prepend", {}), fields.get("env_set", {}), fields.get("args_floor", {}))


def _pinned_args(value: object) -> tuple[str, ...]:
    """``value`` as normalized pinned groups: each a long flag and its values, no flag pinned twice."""
    pinned = normalize_argv(_FIELDS.string_tuple(value, "the pinned args"))
    flags = [token for token in pinned if is_flag(token)]
    if pinned and not is_flag(pinned[0]):
        raise ConfigError(f"the pinned args must start with a flag, got {pinned[0]!r}")
    short = [flag for flag in flags if not flag.startswith("--")]
    if short:
        raise ConfigError(f"a pinned arg must name a long flag, got {short[0]!r}")
    names = [canonical_flag_name(flag) for flag in flags]
    twice = sorted({f"--{name}" for name in names if names.count(name) > 1})
    if twice:
        raise ConfigError(f"the pinned args pin {', '.join(twice)} more than once")
    return pinned


_UNSET_PIN = re.compile(r"--[A-Za-z0-9][A-Za-z0-9_-]*")


def _pinned_unset(value: object, pinned_args: tuple[str, ...]) -> tuple[str, ...]:
    """``value`` as flags pinned unset: each a whole long option without a value, pinned once, and not pinned at a
    value by ``pinned_args`` too."""
    unset = _FIELDS.string_tuple(value, "the pinned-unset flags")
    malformed = [flag for flag in unset if not _UNSET_PIN.fullmatch(flag)]
    if malformed:
        raise ConfigError(f"a flag pinned unset is one long option without a value or a key, got {malformed[0]!r}")
    at_a_value = {canonical_flag_name(token) for token in pinned_args if is_flag(token)}
    names = [canonical_flag_name(flag) for flag in unset]
    twice = sorted({f"--{name}" for name in names if names.count(name) > 1 or name in at_a_value})
    if twice:
        raise ConfigError(f"the server pins {', '.join(twice)} more than once")
    return unset


_SERVER_KEYS = (
    "base",
    "user",
    "candidate",
    "runner",
    "golden",
    "model_path",
    "served_model_name",
    "host",
    "port",
    "gpus",
    "framework_python",
    "source_files",
    "absent_source_files",
    "import_packages",
    "env",
    "cpus",
    "pinned_args",
    "pinned_unset",
)


@dataclass(frozen=True)
class ServerConfig:
    """The launch layers on the base, and the runtime facts (paths, address, GPUs) that stay out of its identity.

    ``user`` and ``candidate`` stay separate layers so a refused flag can be told apart: a candidate's is the
    candidate's failure, a user's or base's stops the line. ``source_files`` are re-hashed before launch;
    ``env_inherit`` names the host environment the server may see. ``framework_python`` is the one interpreter the
    server runs in and the version probe and parser check read. ``import_packages`` are packages beside the
    framework's own whose import roots the probe records. ``cpus`` are the CPUs the server is pinned to; empty, it runs
    on the round's own. Nothing else is kept off them. ``pinned_args`` are ``--flag [value...]`` groups the composed
    launch must end with as given, whichever layer would change or drop them; ``pinned_unset`` are long flags no layer
    of it may set.
    """

    base: BaseRef
    model_path: str
    served_model_name: str
    host: str
    port: int
    gpus: tuple[int, ...]
    framework_python: str
    golden: GoldenUse = GoldenUse.APPLY
    user: LaunchDelta = field(default_factory=LaunchDelta)
    candidate: LaunchDelta = field(default_factory=LaunchDelta)
    runner: RunnerLayer = field(default_factory=RunnerLayer)
    source_files: Mapping[str, str] = field(default_factory=dict)
    absent_source_files: tuple[str, ...] = ()
    import_packages: tuple[str, ...] = ()
    env_inherit: tuple[str, ...] = ()
    cpus: tuple[int, ...] = ()
    pinned_args: tuple[str, ...] = ()
    pinned_unset: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("model_path", "served_model_name", "host", "framework_python"):
            _FIELDS.text(getattr(self, name), f"the server's {name}")
        port = _FIELDS.integer(self.port, "the server port", minimum=1)
        if port > _MAX_PORT:
            raise ConfigError(f"the server port must be at most {_MAX_PORT}, got {port}")
        if not isinstance(self.gpus, tuple) or not self.gpus:
            raise ConfigError(f"the server's gpus must be a non-empty tuple, got {self.gpus!r}")
        for gpu in self.gpus:
            _FIELDS.integer(gpu, "a server gpu", minimum=0)
        _FIELDS.unique(self.gpus, "server gpus")
        object.__setattr__(self, "golden", _FIELDS.enum(GoldenUse, self.golden, "the server's golden use"))
        for path, sha256 in _FIELDS.string_map(self.source_files, "the source files").items():
            _FIELDS.sha256(sha256, f"the sha256 of source file {path}")
        absent = _FIELDS.string_tuple(self.absent_source_files, "the absent source files")
        both = sorted(set(absent) & set(self.source_files))
        if both:
            raise ConfigError(f"source files both present and absent: {', '.join(both)}")
        _FIELDS.string_tuple(self.import_packages, "the import packages")
        _env_names(self.env_inherit, "the inherited env")
        if not isinstance(self.cpus, tuple):
            raise ConfigError(f"the server's cpus must be a tuple, got {self.cpus!r}")
        for cpu in self.cpus:
            _FIELDS.integer(cpu, "a server cpu", minimum=0)
        _FIELDS.unique(self.cpus, "server cpus")
        object.__setattr__(self, "pinned_args", _pinned_args(self.pinned_args))
        object.__setattr__(self, "pinned_unset", _pinned_unset(self.pinned_unset, self.pinned_args))

    def to_document(self) -> dict[str, object]:
        """The server's document; one with no ``cpus``, ``pinned_args`` or ``pinned_unset`` has no such key, as
        configs written before them had."""
        document = {
            "base": self.base.to_document(),
            "user": self.user.to_document(),
            "candidate": self.candidate.to_document(),
            "runner": self.runner.to_document(),
            "golden": self.golden.value,
            "model_path": self.model_path,
            "served_model_name": self.served_model_name,
            "host": self.host,
            "port": self.port,
            "gpus": list(self.gpus),
            "framework_python": self.framework_python,
            "source_files": _sorted(self.source_files),
            "absent_source_files": list(self.absent_source_files),
            "import_packages": list(self.import_packages),
            "env": {"inherit": list(self.env_inherit)},
        }
        if self.cpus:
            document["cpus"] = list(self.cpus)
        if self.pinned_args:
            document["pinned_args"] = list(self.pinned_args)
        if self.pinned_unset:
            document["pinned_unset"] = list(self.pinned_unset)
        return document

    @classmethod
    def from_document(cls, document: object) -> ServerConfig:
        fields = _FIELDS.known(document, _SERVER_KEYS, "the server config")
        env = _FIELDS.known(fields.get("env", {}), ("inherit",), "the server env")
        return cls(
            base=BaseRef.from_document(fields.get("base")),
            user=LaunchDelta.from_document(fields.get("user", {})),
            candidate=LaunchDelta.from_document(fields.get("candidate", {})),
            runner=RunnerLayer.from_document(fields.get("runner", {})),
            golden=fields.get("golden", GoldenUse.APPLY.value),
            model_path=fields.get("model_path"),
            served_model_name=fields.get("served_model_name"),
            host=fields.get("host"),
            port=fields.get("port"),
            gpus=_FIELDS.items(fields.get("gpus"), "the server's gpus"),
            framework_python=fields.get("framework_python"),
            source_files=fields.get("source_files", {}),
            absent_source_files=_FIELDS.strings(fields.get("absent_source_files", ()), "the absent source files"),
            import_packages=_FIELDS.strings(fields.get("import_packages", ()), "the import packages"),
            env_inherit=_FIELDS.strings(env.get("inherit", ()), "the inherited env"),
            cpus=_FIELDS.items(fields.get("cpus", ()), "the server's cpus"),
            pinned_args=_FIELDS.strings(fields.get("pinned_args", ()), "the pinned args"),
            pinned_unset=_FIELDS.strings(fields.get("pinned_unset", ()), "the pinned-unset flags"),
        )


@dataclass(frozen=True)
class PromptDataset:
    """A JSONL file of real prompts a fixed load sends in place of InferenceX's random tokens, one per line as its
    ``prompt`` string or the first of its ``turns``."""

    path: str

    def __post_init__(self) -> None:
        _FIELDS.text(self.path, "the prompt dataset path")
        if not PurePosixPath(self.path).is_absolute():
            raise ConfigError(f"the prompt dataset path must be absolute, got {self.path!r}")

    def to_document(self) -> dict[str, object]:
        return {"path": self.path}

    @classmethod
    def from_document(cls, document: object) -> PromptDataset:
        return cls(_FIELDS.known(document, ("path",), "the prompt dataset").get("path"))


@dataclass(frozen=True)
class FixedWorkload:
    """A fixed-shape load; every client knob is explicit so two arms run the same requests.

    ``dataset`` names the real prompts the load sends, each answered up to ``osl`` tokens; ``None`` sends InferenceX's
    random ``isl``-token prompts, each answered to exactly ``osl`` tokens, whose shape ``random_range_ratio`` varies.
    """

    concurrency: int
    isl: int
    osl: int
    random_range_ratio: float
    num_prompts: int
    num_warmups: int
    seed: int
    warmup_seed: int
    tokenizer_mode: str
    trust_remote_code: bool
    dataset: PromptDataset | None = None

    def __post_init__(self) -> None:
        for name in ("concurrency", "isl", "osl", "num_prompts"):
            _FIELDS.integer(getattr(self, name), f"the fixed {name}", minimum=1)
        for name in ("num_warmups", "seed", "warmup_seed"):
            _FIELDS.integer(getattr(self, name), f"the fixed {name}", minimum=0)
        _fraction(self.random_range_ratio, "the fixed random_range_ratio")
        _FIELDS.text(self.tokenizer_mode, "the fixed tokenizer_mode")
        _FIELDS.boolean(self.trust_remote_code, "the fixed trust_remote_code")
        if self.dataset is not None and not isinstance(self.dataset, PromptDataset):
            raise ConfigError(f"the fixed dataset must be a PromptDataset, got {self.dataset!r}")

    def to_document(self) -> dict[str, object]:
        """The workload's document; a random workload's has no ``dataset`` key, as configs written before it had."""
        document = {key: getattr(self, key) for key in _FIXED_KEYS if key != "dataset"}
        if self.dataset is not None:
            document["dataset"] = self.dataset.to_document()
        return document

    @classmethod
    def from_document(cls, document: object) -> FixedWorkload:
        fields = _FIELDS.known(document, _FIXED_KEYS, "the fixed workload")
        dataset = fields.get("dataset")
        values = {key: fields.get(key) for key in _FIXED_KEYS if key != "dataset"}
        return cls(**values, dataset=None if dataset is None else PromptDataset.from_document(dataset))


_FIXED_KEYS = field_names(FixedWorkload)


@dataclass(frozen=True)
class AgentxWorkload:
    """An AgentX trace replay for ``duration_sec`` of profiling, as InferenceX runs it; no request count bounds it.

    ``client_env`` is the client's ``AIPERF_*`` environment, fast mode pinned off.
    """

    concurrency: int
    dataset: str
    warmup_requests_per_lane: int
    seed: int
    warmup_seed: int
    failed_request_threshold: float
    client_env: Mapping[str, str]
    duration_sec: int = AGENTX_DEFAULT_DURATION_SEC

    def __post_init__(self) -> None:
        _FIELDS.integer(self.concurrency, "the AgentX concurrency", minimum=1)
        _FIELDS.text(self.dataset, "the AgentX dataset")
        _FIELDS.integer(self.duration_sec, "the AgentX duration_sec", minimum=1)
        for name in ("warmup_requests_per_lane", "seed", "warmup_seed"):
            _FIELDS.integer(getattr(self, name), f"the AgentX {name}", minimum=0)
        _fraction(self.failed_request_threshold, "the AgentX failed_request_threshold")
        env = _env_map(self.client_env, "the AgentX client env")
        foreign = sorted(name for name in env if not name.startswith(AGENTX_CLIENT_ENV_PREFIX))
        if foreign:
            raise ConfigError(f"the AgentX client env takes {AGENTX_CLIENT_ENV_PREFIX}* only, got {', '.join(foreign)}")
        if env.get(AGENTX_FAST_MODE_ENV) != "0":
            raise ConfigError(
                f"the AgentX client env must set {AGENTX_FAST_MODE_ENV}=0, got {env.get(AGENTX_FAST_MODE_ENV)!r}"
            )
        object.__setattr__(self, "client_env", env)

    def to_document(self) -> dict[str, object]:
        document = {key: getattr(self, key) for key in _AGENTX_KEYS}
        return {**document, "client_env": _sorted(self.client_env)}

    @classmethod
    def from_document(cls, document: object) -> AgentxWorkload:
        fields = _FIELDS.known(document, _AGENTX_KEYS, "the AgentX workload")
        return cls(**{key: fields.get(key) for key in _AGENTX_KEYS})


_AGENTX_KEYS = field_names(AgentxWorkload)


class ScriptableRunEnv(str, Enum):
    """The env names the round sets for a scriptable script; a param naming one is refused.

    The GPUs are masked as a served round's are: ``ROCR_VISIBLE_DEVICES`` names the cards, ``HIP_VISIBLE_DEVICES`` all
    of them in that order (``0..N-1``), since Ray refuses a ROCr mask without it.

    A profile round sets ``PROFILE=1`` and names its torch trace directory under both framework spellings, the
    contract scriptable scripts were written against.
    """

    RESULT_DIR = "RESULT_DIR"
    RESULT_FILENAME = "RESULT_FILENAME"
    MODEL = "MODEL"
    TP = "TP"
    ROCR_VISIBLE_DEVICES = "ROCR_VISIBLE_DEVICES"
    HIP_VISIBLE_DEVICES = "HIP_VISIBLE_DEVICES"
    QUALITY_REFERENCE = "QUALITY_REFERENCE"
    PROFILE = "PROFILE"
    VLLM_TORCH_PROFILER_DIR = "VLLM_TORCH_PROFILER_DIR"
    SGLANG_TORCH_PROFILER_DIR = "SGLANG_TORCH_PROFILER_DIR"


_SCRIPTABLE_RUN_ENV = frozenset(item.value for item in ScriptableRunEnv)


@dataclass(frozen=True)
class ScriptableWorkload:
    """A run of the scriptable base's script; ``params`` are its env, so they carry no acceptance threshold (D2)."""

    params: Mapping[str, object] = field(default_factory=dict)
    quality_reference: str | None = None

    def __post_init__(self) -> None:
        params = dict(_FIELDS.mapping(self.params, "the scriptable params"))
        for name, value in params.items():
            _FIELDS.matching(_ENV_NAME, name, "a scriptable param name (an environment variable name)")
            if name in _SCRIPTABLE_RUN_ENV:
                raise ConfigError(f"the scriptable param {name} is set by the round")
            if _THRESHOLD_NAME.search(name):
                raise ConfigError(f"the scriptable param {name} is a threshold; the caller judges the result (D2)")
            _scalar(value, f"the scriptable param {name}")
        object.__setattr__(self, "params", params)
        _FIELDS.optional_text(self.quality_reference, "the scriptable quality reference")

    def to_document(self) -> dict[str, object]:
        return {"params": _sorted(self.params), "quality_reference": self.quality_reference}

    @classmethod
    def from_document(cls, document: object) -> ScriptableWorkload:
        fields = _FIELDS.known(document, field_names(cls), "the scriptable workload")
        return cls(fields.get("params", {}), fields.get("quality_reference"))


@dataclass(frozen=True)
class MlperfWorkload:
    """One ``run_agentic.sh`` perf run from the ``endpoints_dir`` checkout.

    ``model`` is the name the harness requests, so the round's server serves under it; ``dataset`` is the trajectory
    corpus and ``tokenizer`` the directory the harness counts tokens with.
    """

    concurrency: int
    trajectories: int
    flow: str
    model: str
    hardware: str
    dataset: str
    tokenizer: str
    endpoints_dir: str

    def __post_init__(self) -> None:
        _FIELDS.integer(self.concurrency, "the MLPerf concurrency", minimum=1)
        _FIELDS.integer(self.trajectories, "the MLPerf trajectories", minimum=1)
        for name in _MLPERF_KEYS[2:]:
            _FIELDS.text(getattr(self, name), f"the MLPerf {name}")

    def to_document(self) -> dict[str, object]:
        return {key: getattr(self, key) for key in _MLPERF_KEYS}

    @classmethod
    def from_document(cls, document: object) -> MlperfWorkload:
        fields = _FIELDS.known(document, _MLPERF_KEYS, "the MLPerf workload")
        return cls(**{key: fields.get(key) for key in _MLPERF_KEYS})


_MLPERF_KEYS = field_names(MlperfWorkload)


#: The window fields each workload's capture needs; the caller computes them (``_profile_setup``).
_PROFILE_WINDOW = {
    WorkloadKind.FIXED: ("num_prompts", "delay_iters", "max_iters"),
    WorkloadKind.AGENTX: ("agentx_open_after_sec", "agentx_duration_sec"),
    #: The script's whole run is the window.
    WorkloadKind.SCRIPTABLE: (),
}


@dataclass(frozen=True)
class ProfileConfig:
    """A torch-profiler capture window; a disabled profile carries no window."""

    enabled: bool
    start_body: Mapping[str, object] | None = None
    num_prompts: int | None = None
    delay_iters: int | None = None
    max_iters: int | None = None
    agentx_open_after_sec: float | None = None
    agentx_duration_sec: float | None = None

    def __post_init__(self) -> None:
        _FIELDS.boolean(self.enabled, "the profile's enabled")
        if self.start_body is not None:
            object.__setattr__(self, "start_body", dict(_FIELDS.mapping(self.start_body, "the profile start body")))
        _FIELDS.optional_integer(self.num_prompts, "the profile num_prompts", minimum=1)
        _FIELDS.optional_integer(self.delay_iters, "the profile delay_iters", minimum=0)
        _FIELDS.optional_integer(self.max_iters, "the profile max_iters", minimum=1)
        if self.agentx_open_after_sec is not None:
            _FIELDS.number(self.agentx_open_after_sec, "the profile agentx_open_after_sec")
        if self.agentx_duration_sec is not None:
            _positive(self.agentx_duration_sec, "the profile agentx_duration_sec")
        if not self.enabled and any(getattr(self, key) is not None for key in _PROFILE_KEYS[1:]):
            raise ConfigError("a disabled profile carries no capture window")

    def check_window(self, kind: WorkloadKind) -> None:
        missing = [key for key in _PROFILE_WINDOW.get(kind, ()) if getattr(self, key) is None]
        if kind not in _PROFILE_WINDOW or missing:
            raise ConfigError(
                f"a {kind.value} profile needs {', '.join(missing) or 'a fixed, AgentX or scriptable workload'}"
            )

    def to_document(self) -> dict[str, object]:
        return {key: getattr(self, key) for key in _PROFILE_KEYS}

    @classmethod
    def from_document(cls, document: object) -> ProfileConfig:
        fields = _FIELDS.known(document, _PROFILE_KEYS, "the profile config")
        return cls(**{key: fields.get(key) for key in _PROFILE_KEYS})


_PROFILE_KEYS = field_names(ProfileConfig)


@dataclass(frozen=True)
class EvalProbe:
    """The truncation probe's thresholds, which the caller passes in (D2): nothing here defaults them."""

    enabled: bool
    min_samples: int
    length_ratio: float

    def __post_init__(self) -> None:
        _FIELDS.boolean(self.enabled, "the probe's enabled")
        _FIELDS.integer(self.min_samples, "the probe's min_samples", minimum=1)
        _positive(self.length_ratio, "the probe's length_ratio")

    def to_document(self) -> dict[str, object]:
        return {"enabled": self.enabled, "min_samples": self.min_samples, "length_ratio": self.length_ratio}

    @classmethod
    def from_document(cls, document: object) -> EvalProbe:
        keys = field_names(cls)
        fields = _FIELDS.known(document, keys, "the eval probe")
        missing = [key for key in keys if key not in fields]
        if missing:
            raise ConfigError(f"the eval probe must set {', '.join(missing)}")
        return cls(**{key: fields.get(key) for key in keys})


@dataclass(frozen=True)
class EvalConfig:
    """The accuracy eval run after the load, on the same server. ``limit`` None scores the whole task."""

    enabled: bool
    num_fewshot: int
    concurrency: int
    probe: EvalProbe
    limit: int | None = None
    task: EvalTask = EvalTask.GSM8K
    max_tokens_cap: int = DEFAULT_MAX_TOKENS_CAP

    def __post_init__(self) -> None:
        _FIELDS.boolean(self.enabled, "the eval's enabled")
        _FIELDS.integer(self.num_fewshot, "the eval's num_fewshot", minimum=0)
        _FIELDS.integer(self.concurrency, "the eval's concurrency", minimum=1)
        _FIELDS.optional_integer(self.limit, "the eval's limit", minimum=1)
        object.__setattr__(self, "task", _FIELDS.enum(EvalTask, self.task, "the eval's task"))
        _FIELDS.integer(self.max_tokens_cap, "the eval's max_tokens_cap", minimum=1)
        if not isinstance(self.probe, EvalProbe):
            raise ConfigError(f"the eval's probe must be set, got {self.probe!r}")

    def to_document(self) -> dict[str, object]:
        return {
            "enabled": self.enabled,
            "task": self.task.value,
            "limit": self.limit,
            "num_fewshot": self.num_fewshot,
            "concurrency": self.concurrency,
            "max_tokens_cap": self.max_tokens_cap,
            "probe": self.probe.to_document(),
        }

    @classmethod
    def from_document(cls, document: object) -> EvalConfig:
        fields = _FIELDS.known(document, field_names(cls), "the eval config")
        if fields.get("probe") is None:
            raise ConfigError("the eval config must set probe; its thresholds come from the caller")
        return cls(
            enabled=fields.get("enabled"),
            task=fields.get("task", EvalTask.GSM8K.value),
            limit=fields.get("limit"),
            num_fewshot=fields.get("num_fewshot"),
            concurrency=fields.get("concurrency"),
            max_tokens_cap=fields.get("max_tokens_cap", DEFAULT_MAX_TOKENS_CAP),
            probe=EvalProbe.from_document(fields.get("probe")),
        )


@dataclass(frozen=True)
class GpuTelemetry:
    enabled: bool
    interval_sec: float

    def __post_init__(self) -> None:
        _FIELDS.boolean(self.enabled, "the GPU telemetry's enabled")
        _positive(self.interval_sec, "the GPU telemetry interval")
        try:
            fast_interval(self.interval_sec)
        except ValueError as exc:
            raise ConfigError(str(exc)) from None

    def to_document(self) -> dict[str, object]:
        return {"enabled": self.enabled, "interval_sec": self.interval_sec}

    @classmethod
    def from_document(cls, document: object) -> GpuTelemetry:
        fields = _FIELDS.known(document, field_names(cls), "the GPU telemetry")
        return cls(fields.get("enabled"), fields.get("interval_sec"))


@dataclass(frozen=True)
class Telemetry:
    """What the round samples: its GPUs, and with ``kv`` the server's ``/metrics``, which the runner then turns on."""

    gpu: GpuTelemetry
    kv: bool

    def __post_init__(self) -> None:
        _FIELDS.boolean(self.kv, "the KV telemetry's enabled")

    def to_document(self) -> dict[str, object]:
        return {"gpu": self.gpu.to_document(), "kv": {"enabled": self.kv}}

    @classmethod
    def from_document(cls, document: object) -> Telemetry:
        fields = _FIELDS.known(document, field_names(cls), "the telemetry config")
        kv = _FIELDS.known(fields.get("kv"), ("enabled",), "the KV telemetry")
        return cls(GpuTelemetry.from_document(fields.get("gpu")), kv.get("enabled"))


@dataclass(frozen=True)
class Lifecycle:
    """Who owns the server (D14). ``boot`` and ``reuse`` hand it across rounds through ``pid_dir``."""

    mode: LifecycleMode
    pid_dir: str | None = None

    def __post_init__(self) -> None:
        mode = _FIELDS.enum(LifecycleMode, self.mode, "the lifecycle mode")
        object.__setattr__(self, "mode", mode)
        _FIELDS.optional_text(self.pid_dir, "the lifecycle pid_dir")
        if (mode in _PID_DIR_MODES) != (self.pid_dir is not None):
            raise ConfigError(f"a pid_dir is set exactly for boot and reuse, got {mode.value} with {self.pid_dir!r}")

    def to_document(self) -> dict[str, object]:
        return {"mode": self.mode.value, "pid_dir": self.pid_dir}

    @classmethod
    def from_document(cls, document: object) -> Lifecycle:
        fields = _FIELDS.known(document, field_names(cls), "the lifecycle")
        return cls(fields.get("mode"), fields.get("pid_dir"))


_DEADLINE_KEYS = ("boot_sec", "round_sec", "eval_sec", "silence_sec", "pre_ready_silence_sec", "deadline_unix")
#: The optional key a config carries only when its round has a boot budget.
_BOOT_BUDGET_KEY = "boot_budget_sec"


@dataclass(frozen=True)
class Deadlines:
    """The round's time budgets; aiter JIT builds do not count against ``boot_sec``.

    ``boot_budget_sec`` is the boot budget the test that runs the round gave its server (a run's ``--boot-budget-sec``),
    ``None`` for none: the guard then holds the framework's own ready timeout past it (``compose.ready_timeout_sec``).
    """

    boot_sec: float
    round_sec: float
    eval_sec: float
    silence_sec: float
    pre_ready_silence_sec: float = DEFAULT_PRE_READY_SILENCE_SEC
    deadline_unix: int | None = None
    boot_budget_sec: float | None = None

    def __post_init__(self) -> None:
        for name in _DEADLINE_KEYS[:-1]:
            _positive(getattr(self, name), f"the {name} deadline")
        _FIELDS.optional_integer(self.deadline_unix, "the absolute deadline", minimum=0)
        if self.boot_budget_sec is not None:
            _positive(self.boot_budget_sec, "the boot budget")

    def to_document(self) -> dict[str, object]:
        document = {key: getattr(self, key) for key in _DEADLINE_KEYS}
        if self.boot_budget_sec is not None:
            document[_BOOT_BUDGET_KEY] = self.boot_budget_sec
        return document

    @classmethod
    def from_document(cls, document: object) -> Deadlines:
        fields = _FIELDS.known(document, (*_DEADLINE_KEYS, _BOOT_BUDGET_KEY), "the deadlines")
        required = {key: fields.get(key) for key in _DEADLINE_KEYS[:4]}
        optional = (*_DEADLINE_KEYS[4:], _BOOT_BUDGET_KEY)
        return cls(**required, **{key: fields[key] for key in optional if key in fields})


@dataclass(frozen=True)
class RunPaths:
    """Where the round writes (``run_dir``, absent or empty) and the staged tools it runs (D11)."""

    run_dir: str
    tool_cache: str
    tool_manifest_sha256: str

    def __post_init__(self) -> None:
        _FIELDS.text(self.run_dir, "the run_dir")
        _FIELDS.text(self.tool_cache, "the tool cache")
        _FIELDS.sha256(self.tool_manifest_sha256, "the tool manifest sha256")

    def to_document(self) -> dict[str, object]:
        return {
            "run_dir": self.run_dir,
            "tool_cache": self.tool_cache,
            "tool_manifest_sha256": self.tool_manifest_sha256,
        }

    @classmethod
    def from_document(cls, document: object) -> RunPaths:
        keys = field_names(cls)
        fields = _FIELDS.known(document, keys, "the paths")
        return cls(*(fields.get(key) for key in keys))


#: The workload kinds with a config section; each section is the field named by its kind's value.
_SECTIONED_WORKLOADS = (WorkloadKind.FIXED, WorkloadKind.AGENTX, WorkloadKind.SCRIPTABLE, WorkloadKind.MLPERF)
_BASE_WORKLOAD = {
    WorkloadKind.FIXED: Workload.FIXED,
    WorkloadKind.AGENTX: Workload.AGENTX,
    WorkloadKind.SCRIPTABLE: Workload.SCRIPTABLE,
}


@dataclass(frozen=True)
class SuiteConfig:
    """One round's config. The section named by ``workload`` is set and the others are not."""

    server: ServerConfig
    workload: WorkloadKind
    eval: EvalConfig
    telemetry: Telemetry
    lifecycle: Lifecycle
    deadlines: Deadlines
    paths: RunPaths
    profile: ProfileConfig = field(default_factory=lambda: ProfileConfig(enabled=False))
    fixed: FixedWorkload | None = None
    agentx: AgentxWorkload | None = None
    scriptable: ScriptableWorkload | None = None
    mlperf: MlperfWorkload | None = None

    def __post_init__(self) -> None:
        kind = _FIELDS.enum(WorkloadKind, self.workload, "the workload kind")
        object.__setattr__(self, "workload", kind)
        present = sorted(item.value for item in _SECTIONED_WORKLOADS if getattr(self, item.value) is not None)
        expected = [kind.value] if kind in _SECTIONED_WORKLOADS else []
        if present != expected:
            raise ConfigError(f"a {kind.value} workload sets {expected or 'no workload section'}, got {present}")
        if kind is WorkloadKind.NONE and not (self.lifecycle.mode is LifecycleMode.BOOT or self.eval.enabled):
            raise ConfigError("a round with no workload boots a server or runs eval")
        if kind is WorkloadKind.SCRIPTABLE and self.eval.enabled:
            raise ConfigError("a scriptable round runs no eval: its script serves no endpoint lm-eval can query")
        if self.server.golden is GoldenUse.EXCLUDE and not (kind is WorkloadKind.NONE and self.eval.enabled):
            raise ConfigError("golden exclude is the accuracy round: no workload, eval enabled")
        if self.mlperf is not None and self.mlperf.model != self.server.served_model_name:
            raise ConfigError(
                f"the MLPerf harness requests {self.mlperf.model!r}, the server serves {self.server.served_model_name!r}"
            )
        if self.profile.enabled:
            if self.lifecycle.mode is not LifecycleMode.OWN:
                raise ConfigError(f"a profile round owns its server, got lifecycle {self.lifecycle.mode.value}")
            self.profile.check_window(kind)

    def check_base(self, base: BaseLaunch) -> None:
        """Refuse ``base`` unless it is the base this config names and can serve the config's golden use."""

        if base.digest() != self.server.base.digest:
            raise ConfigError(
                f"base_digest_mismatch: the config names {self.server.base.digest}, the base gives {base.digest()}"
            )
        if self.server.golden is not GoldenUse.APPLY and base.golden_al is None:
            raise ConfigError(
                f"golden {self.server.golden.value} needs a base with a golden layer, and this base has none"
            )
        expected = _BASE_WORKLOAD.get(self.workload)
        if expected is not None and base.query.workload is not expected:
            raise ConfigError(
                f"a {self.workload.value} round needs a {expected.value} base, got {base.query.workload.value}"
            )

    def to_document(self) -> dict[str, object]:
        sections = {item.value: getattr(self, item.value) for item in _SECTIONED_WORKLOADS}
        return {
            "schema": CONFIG_SCHEMA,
            "server": self.server.to_document(),
            "workload": {"kind": self.workload.value},
            **{name: None if section is None else section.to_document() for name, section in sections.items()},
            "profile": self.profile.to_document(),
            "eval": self.eval.to_document(),
            "telemetry": self.telemetry.to_document(),
            "lifecycle": self.lifecycle.to_document(),
            "deadlines": self.deadlines.to_document(),
            "paths": self.paths.to_document(),
        }

    @classmethod
    def from_document(cls, document: object) -> SuiteConfig:
        fields = _FIELDS.known(document, ("schema", *field_names(cls)), "a suite config")
        if fields.get("schema") != CONFIG_SCHEMA:
            raise ConfigError(f"suite config schema {fields.get('schema')!r} is not {CONFIG_SCHEMA}")
        if fields.get("eval") is None:
            raise ConfigError("a suite config must set eval, with its probe")
        workload = _FIELDS.known(fields.get("workload"), ("kind",), "the workload")
        profile = fields.get("profile")
        return cls(
            server=ServerConfig.from_document(fields.get("server")),
            workload=workload.get("kind"),
            fixed=None if fields.get("fixed") is None else FixedWorkload.from_document(fields.get("fixed")),
            agentx=None if fields.get("agentx") is None else AgentxWorkload.from_document(fields.get("agentx")),
            scriptable=(
                None if fields.get("scriptable") is None else ScriptableWorkload.from_document(fields.get("scriptable"))
            ),
            mlperf=None if fields.get("mlperf") is None else MlperfWorkload.from_document(fields.get("mlperf")),
            profile=ProfileConfig(enabled=False) if profile is None else ProfileConfig.from_document(profile),
            eval=EvalConfig.from_document(fields.get("eval")),
            telemetry=Telemetry.from_document(fields.get("telemetry")),
            lifecycle=Lifecycle.from_document(fields.get("lifecycle")),
            deadlines=Deadlines.from_document(fields.get("deadlines")),
            paths=RunPaths.from_document(fields.get("paths")),
        )


__all__ = [
    "AGENTX_CLIENT_ENV_PREFIX",
    "AGENTX_DEFAULT_DURATION_SEC",
    "AGENTX_FAST_MODE_ENV",
    "CONFIG_SCHEMA",
    "DEFAULT_MAX_TOKENS_CAP",
    "DEFAULT_PRE_READY_SILENCE_SEC",
    "PRE_READY_BUSY_SILENCE_SEC",
    "AgentxWorkload",
    "BaseRef",
    "ConfigError",
    "Deadlines",
    "EvalConfig",
    "EvalProbe",
    "EvalTask",
    "FixedWorkload",
    "GoldenUse",
    "GpuTelemetry",
    "LaunchDelta",
    "Lifecycle",
    "LifecycleMode",
    "MlperfWorkload",
    "ProfileConfig",
    "PromptDataset",
    "RunPaths",
    "RunnerLayer",
    "ScriptableRunEnv",
    "ScriptableWorkload",
    "ServerConfig",
    "SuiteConfig",
    "Telemetry",
    "WorkloadKind",
]
