# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""What a kernel is, decided in one place: its category, whether it is a
collective, whether it is one of ruppell's own step markers.

Every reader takes its answer from here: the run database (`names.category`),
birdeye's tables, the rules, and the viewer, which adds a category of its own
for the step markers and maps the categories onto its palette. A second list
of patterns anywhere else is a second answer: the viewer had one, and called
a hipBLASLt GEMM "other" and expert-parallel traffic computation.

A kernel's category comes from its name first. Where the name gives no hint
(`other`), or says only that it is a top-k, the kernel's op and the module it
ran under decide (`categorize(name, op, scope)`, below the rules): a sampler's
`_temperature_kernel` is known by `runner.sample_tokens`, an attention
kernel named `_fwd_kernel` by its op or by `self_attn.attn`, and a bare
`topk` under an indexer is attention, not MoE routing. A name that says what
the kernel is keeps its class wherever it runs: a GEMM under an attention
module is a GEMM.

A host that knows its model can say more: a file of its own rules
(`RUPPELL_CLASSES`, or `--classes FILE`; `load`, below), which come before
these and may name categories of their own. The run database records the
rules it was built with, and is rebuilt when they change.

The names: one ordered rule list. A rule is
(category, pattern, unless): the first rule whose pattern matches
the lower-cased demangled name, and whose `unless` (if any) does not, names
the category. Order matters where names carry several hints:

- collectives first (`limits.COLLECTIVE`, the classifier every ruppell output
  uses): FlashInfer's `trtllm_mnnvl_allreduce` and vLLM's
  `cross_device_reduce` would otherwise read as attention or reduce;
- copies and fills next (`__amd_rocclr_copyBuffer`, `memcpy`, `memset`);
- Triton's generated kernels (`triton_` prefix: Inductor's `triton_poi_`,
  `triton_red_`, `triton_per_`), before any rule reads `add` or `sum` in
  their fused names;
- sampling before MoE (`TopKTopPSamplingFromProbKernel` and
  `_topk_topp_kernel` are a sampler's top-k and top-p, not MoE routing). A
  sampler's kernels that say `sample`, `sampled` or `topp` between
  underscores are a sampler's too (`greedy_sample_kernel`,
  `_gumbel_sample_kernel`, `_topp_sb_step_kernel`);
- an attention indexer's kernels before MoE: its top-k and index transforms
  (`_dsv4_topk_kernel`, `fast_topk_transform_fused`, `top_k_per_row_decode`,
  `sgl_kernel::fast_topk`) are a top-k too, and belong to attention with the
  rest of the indexer (`indexer_*`); so do sparse and paged decode kernels
  that say neither `attn` nor `mla` (`_pa_decode_sparse_*`,
  `_aiter_sparse_decode_reduce`, which the word `reduce` would misplace);
- MoE before GEMM and attention (`fused_moe`, `fmoe`, `moe::dev::*`, a bare
  `topk` as the routing step, and the router: `_router_gemv_split_k`,
  `_router_gate`). A grouped GEMM is a GEMM, as its aten op is: the rule
  does not read `grouped_gemm` as MoE;
- attention before GEMM (a kernel that scores attention is attention, whatever GEMM it names);
- norm before elementwise and quantization (`_q_kv_norm_quant_kernel`,
  `vectorized_layer_norm_kernel`), unless the name is a GEMM
  (`hc_prenorm_gemm_impl`). A fused norm that names
  the GEMM before it is still a norm: its sum of squares says so (`sqrsum`);
- quantization (`mxfp8_quantize`, `*_quant*`) is elementwise unless the name
  is a GEMM;
- a state-space model's kernels before convolution (`conv`): a selective
  scan, and the causal convolution that feeds it
  (`_causal_conv1d_update_kernel`), are `state-space`;
- a convolution's kernels before GEMM: an implicit-GEMM convolution
  (`igemm_fwd_*`) is a convolution, not a GEMM;
- a loss before reduce: the kernels of a cross-entropy or an NLL loss
  (`cunn_ClassNLLCriterion_updateOutput_kernel`, `nll_loss_forward_*`) are
  `loss`. The softmax before them is a reduction, as anywhere;
- GEMM (`gemm`, `gemv`, hipBLASLt `Cijk_`,
  `bmm`, `matmul`, `_mm`, `*linear_kernel`);
- hyper-connection kernels (`hc_boundary_*`, `_hc_mix_reduce_sinkhorn_vec`)
  after GEMM and before reduce: they have no class of their own, and the
  word `reduce` in a name does not make one a reduction;
- elementwise, then reduce;
- anything else is `other`. A hand-written Triton kernel is named after its
  Python function (`_zero_kv_blocks_kernel`) and cannot be told apart.

`tests/test_birdeye_offline.py` checks the rules on kernel names taken from
real traces (vLLM runs, the PyTorch demo, MI350 DSV4.1 runs), and that
every reader gives each of those names the same category.
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
import re
from typing import Dict, List, Optional, Tuple

from ruppell.limits import COLLECTIVE, is_collective  # noqa: F401  (is_collective: asked here as well)
from ruppell.refusal import Refusal

# ruppell's categories, each by its name: what the rules below give a kernel, and what every reader shows.
GEMM = "GEMM"
ATTENTION = "attention"
MOE = "MoE"
NORM = "norm"
ELEMENTWISE = "elementwise"
REDUCE = "reduce"
COMM = "comm"  # a collective's kernels
MEMCPY = "memcpy"
MEMSET = "memset"
TRITON = "triton"  # Triton's generated kernels
OTHER = "other"  # a name that gives no hint
CONV = "conv"
STATE_SPACE = "state-space"
LOSS = "loss"

# `conv`, `state-space` and `loss` came after the others and are listed after them: a category's place in this
# list is its number in the tables' SQL and in the viewer's bundle.
CATEGORIES = [
    GEMM,
    ATTENTION,
    MOE,
    NORM,
    ELEMENTWISE,
    REDUCE,
    COMM,
    MEMCPY,
    MEMSET,
    TRITON,
    OTHER,
    CONV,
    STATE_SPACE,
    LOSS,
]

#: The kernel ruppell launches to mark a step's begin and end on the GPU's timeline. It is not the
#: program's work: no table counts it, and the viewer gives it a category of its own.
MARKER = "ruppell_step_marker"

_GEMM_HINT = r"gemm|gemv|matmul|cijk_|_mm_|_mm$|bmm_"

RULES: List[Tuple[str, re.Pattern, Optional[re.Pattern]]] = [
    (COMM, COLLECTIVE, None),
    (MEMCPY, re.compile(r"memcpy|copybuffer|memory_copy|^copy_(dtod|htod|dtoh)"), None),
    (MEMSET, re.compile(r"memset|fillbuffer"), None),
    (TRITON, re.compile(r"^triton_"), None),
    (REDUCE, re.compile(r"sampling|sampler|topk_?topp|top_?k_?top_?p|(^|_)sampled?(_|$)|(^|_)top_?p(_|$)"), None),
    (
        ATTENTION,
        re.compile(
            r"indexer|topk_transform|top_k_per_row|dsv4_topk|deepseek_v4_topk|fast_topk|"
            r"(^|_)pa_(decode|prefill)|sparse_(decode|prefill)"
        ),
        None,
    ),
    (MOE, re.compile(r"moe|fmoe|topk|top_k|expert|(^|_)router_"), None),
    (
        ATTENTION,
        re.compile(
            r"fmha|flash_?attn|flash_fwd|flash_bwd|flashattn|flashmla|flash_mla|sdpa|scaled_dot_product|"
            r"paged_?attention|paged_attn|unified_attention|attention|_attn|attn_|(^|[^a-z])mla|_mla|mla_|mha_|_mha|"
            r"mqa|gqa|batchdecode|batchprefill|decode_attention|prefill_attention|sparse_attn|"
            r"reshape_and_cache|concat_and_cache|delta_rule|gated_delta|flashinfergdn"
        ),
        None,
    ),
    (NORM, re.compile(r"rms_?norm|layer_?norm|group_?norm|batch_?norm|instance_?norm|norm"), re.compile(r"gemm")),
    (NORM, re.compile(r"sqrsum|sqr_sum"), None),
    (ELEMENTWISE, re.compile(r"quantiz|_quant|quant_"), re.compile(_GEMM_HINT)),
    (STATE_SPACE, re.compile(r"mamba|selective_?scan|(^|_)ssm(_|$)|causal_conv"), None),
    (CONV, re.compile(r"igemm|im2col|winograd|conv[123]d|conv(olution)?_?(fwd|bwd|forward|backward|direct)"), None),
    (
        GEMM,
        re.compile(
            _GEMM_HINT + r"|hipblaslt|_linear_kernel|linear_kernel|"
            r"splitkreduce|^cijk|mfma_gemm"
        ),
        None,
    ),
    (OTHER, re.compile(r"(^|_)m?hc_|sinkhorn"), None),
    (
        ELEMENTWISE,
        re.compile(
            r"elementwise|vectorized|unrolled|act_and_mul|silu|gelu|swiglu|relu|sigmoid|tanh|rotary|(^|_)rope|rope_|"
            r"_rope|cast|copy_kernel|direct_copy|fill|index_select|indexselect|gather|scatter|"
            r"add_kernel|mul_kernel|_add_|_mul_"
        ),
        None,
    ),
    (LOSS, re.compile(r"cross_?entropy|nll_?loss|classnllcriterion|(^|_)bce(_|$)"), None),
    (REDUCE, re.compile(r"reduce|softmax|argmax|argmin|cumsum|scan|sort|radix|mean|_sum|sum_"), None),
]


def _lower(name: Optional[str]) -> str:
    s = (name or "").strip().lower()
    return s[5:] if s.startswith("void ") else s


def by_name(name: str) -> str:
    """The category a kernel's name alone gives (its demangled name, full or short)."""
    s = _lower(name)
    for cat, pat, unless in RULES:
        if pat.search(s) and not (unless is not None and unless.search(s)):
            return cat
    return OTHER


# What a module path says of a kernel whose name does not: its parts, the innermost first. A part is a
# module's name in the model (`self_attn`, `input_layernorm`, `sample_tokens`), or a module's class.
SCOPE_RULES: List[Tuple[str, re.Pattern]] = [
    (REDUCE, re.compile(r"sampl|logits_?process")),
    (ATTENTION, re.compile(r"attn|attention|indexer")),
    (NORM, re.compile(r"norm")),
    (MOE, re.compile(r"(^|_)(moe|experts?)(_|$)")),
]
# a name that says top-k and nothing of MoE: the routing step by default, an indexer's or a sampler's
# when the module says so
_BARE_TOPK = re.compile(r"topk|top_k")
_SAYS_MOE = re.compile(r"moe|fmoe|expert|(^|_)router_")


def scope_category(scope: Optional[str]) -> Optional[str]:
    """The category a module path gives, from its innermost part outwards, or None. A range's text
    (`nvtx:...`) is not a module path."""
    s = (scope or "").strip().lower()
    if s.startswith("bwd:"):
        s = s[4:]
    if not s or s.startswith("nvtx:"):
        return None
    for part in reversed(re.split(r"[./]", s)):
        for cat, pat in SCOPE_RULES:
            if pat.search(part):
                return cat
    return None


def _hint(op: Optional[str], scope: Optional[str]) -> Optional[str]:
    """What the op and the module say: a registered op whose name decides (an aten GEMM, an attention op),
    else the module path, else the module's class where that is the op."""
    return op_category(op) or scope_category(scope) or (scope_category(op) if op and "::" not in op else None)


# ---- the module a kernel ran under ---------------------------------------------------------------------

#: A layer's number in a module path: `model.layers.12.self_attn` and `model.layers.13.self_attn` are one
#: module, `model.layers.*.self_attn`.
LAYER = re.compile(r"\.\d+(?=\.|$)")
#: How the backward pass's scopes are marked.
BACKWARD = "bwd:"


def module(scope: Optional[str]) -> Optional[str]:
    """A scope's module: its path with the layers' numbers folded, and the backward pass's mark taken off.
    None for no scope."""
    if not scope:
        return None
    s = scope[len(BACKWARD) :] if scope.startswith(BACKWARD) else scope
    return LAYER.sub(".*", s)


def pass_of(scope: Optional[str]) -> str:
    """The pass a scope belongs to: "backward" for one marked so, else "forward"."""
    return "backward" if scope and scope.startswith(BACKWARD) else "forward"


# ---- a host's own rules ------------------------------------------------------------------------------

#: The rules file's format, and the switch that names the file (the commands' --classes sets it).
FORMAT = "ruppell.classes/1"
ENV = "RUPPELL_CLASSES"
#: The keys of a rule's patterns in a rules file, in the order `Rules.match` takes what each is searched in:
#: the kernel's name, its op, its module path.
PATTERN_KEYS = ("name", "op", "scope")


class Rules:
    """A host's rules, from a file: {"format": "ruppell.classes/1", "rules": [{"category": C, "name": RE,
    "op": RE, "scope": RE}, ...]}. A rule has a category and one pattern or more; it matches a kernel when
    every pattern it gives is found (regular expressions, searched without regard to case) in the kernel's
    name, its op and its module path. The first rule that matches names the category, before any rule of
    ruppell's own. A category may be a new one."""

    def __init__(self, path: str, rules: List[dict]):
        self.path = os.path.abspath(path)
        self.rules = [{k: r[k] for k in ("category", *PATTERN_KEYS) if r.get(k) is not None} for r in rules]
        self._compiled = [
            (r["category"], *(re.compile(r[k], re.IGNORECASE) if k in r else None for k in PATTERN_KEYS))
            for r in self.rules
        ]
        # what the database records, and the digest its key holds: the rules, not the file's path or layout
        self.text = json.dumps({"format": FORMAT, "rules": self.rules}, sort_keys=True)
        self.digest = hashlib.sha256(self.text.encode()).hexdigest()[:16]

    def match(self, name: str, op: Optional[str], scope: Optional[str]) -> Optional[str]:
        for cat, pn, po, ps in self._compiled:
            if (
                (pn is None or pn.search(name))
                and (po is None or (op is not None and po.search(op)))
                and (ps is None or (scope is not None and ps.search(scope)))
            ):
                return cat
        return None

    def categories(self) -> List[str]:
        """The categories the rules name that ruppell does not have, in the order they first appear."""
        out: List[str] = []
        for r in self.rules:
            if r["category"] not in CATEGORIES and r["category"] not in out:
                out.append(r["category"])
        return out


def _bad(path: str, why: str):
    raise Refusal(f"{path}: not a classes file ({why})")


def load(path: str) -> Rules:
    """The rules in a classes file, or a refusal that says what is wrong with it."""
    try:
        with open(path, encoding="utf-8") as f:
            doc = json.load(f)
    except OSError as e:
        raise Refusal(f"{path}: the classes file cannot be read ({e.strerror or e})") from None
    except ValueError as e:
        _bad(path, f"it is not JSON: {e}")
    if not isinstance(doc, dict) or doc.get("format") != FORMAT:
        _bad(path, f'its "format" is not "{FORMAT}"')
    rules = doc.get("rules")
    if not isinstance(rules, list):
        _bad(path, 'it has no list "rules"')
    for i, r in enumerate(rules, 1):
        if not isinstance(r, dict) or not isinstance(r.get("category"), str) or not r["category"].strip():
            _bad(path, f"rule {i} has no category")
        if r["category"] == "marker":
            _bad(path, f'rule {i}: "marker" is the viewer\'s own category')
        if not any(r.get(k) is not None for k in PATTERN_KEYS):
            _bad(path, f"rule {i} has no name, op or scope pattern")
        for k in PATTERN_KEYS:
            if r.get(k) is None:
                continue
            try:
                re.compile(str(r[k]))
            except re.error as e:
                _bad(path, f"rule {i}: its {k} pattern is not a regular expression ({e})")
            if not isinstance(r[k], str):
                _bad(path, f"rule {i}: its {k} pattern is not a string")
    return Rules(path, rules)


@functools.lru_cache(maxsize=8)
def _loaded(path: str, _mtime_ns: int, _size: int) -> Rules:
    """The rules of a file. Its time and size are part of the cache's key, so a changed file is read again."""
    return load(path)


def user() -> Optional[Rules]:
    """The host's rules in force: RUPPELL_CLASSES's file, or None. Read again when the file changes."""
    path = os.environ.get(ENV)
    if not path:
        return None
    try:
        st = os.stat(path)
    except OSError as e:
        raise Refusal(f"{path}: the classes file cannot be read ({e.strerror or e})") from None
    return _loaded(os.path.abspath(path), st.st_mtime_ns, st.st_size)


def categories() -> List[str]:
    """Every category in force: ruppell's, then the ones the host's rules add."""
    u = user()
    return list(CATEGORIES) + (u.categories() if u is not None else [])


def categorize(name: str, op: Optional[str] = None, scope: Optional[str] = None) -> str:
    """The category of one kernel: a host's rule's when one matches; else its name's, and where the name
    gives no hint, or says only top-k, what its op and its module say. With neither, the name's alone."""
    return _categorize(name, op, scope, user())


def _categorize(name: str, op: Optional[str], scope: Optional[str], rules: Optional[Rules]) -> str:
    if rules is not None:
        own = rules.match(_lower(name), op, scope)
        if own is not None:
            return own
    cat = by_name(name)
    if op is None and scope is None:
        return cat
    if cat == OTHER:
        return _hint(op, scope) or OTHER
    if cat == MOE:
        s = _lower(name)
        if _BARE_TOPK.search(s) and not _SAYS_MOE.search(s):
            hint = _hint(op, scope)
            if hint in (ATTENTION, REDUCE):
                return hint
    return cat


def classes(names: List[str], ops: List[Optional[str]], scopes: List[Optional[str]], triples) -> List[str]:
    """The category of each (name id, op id, scope id) in ``triples`` (ids into the three lists; an id
    below 0 is none): what the run database stores, and what every table and the viewer use."""
    cache: Dict[tuple, str] = {}
    rules = user()
    out = []
    for n, o, sc in triples:
        key = (int(n), int(o), int(sc))
        c = cache.get(key)
        if c is None:
            c = cache[key] = _categorize(
                names[key[0]], ops[key[1]] if key[1] >= 0 else None, scopes[key[2]] if key[2] >= 0 else None, rules
            )
        out.append(c)
    return out


def is_marker(name: str) -> bool:
    """Whether a kernel is one of ruppell's step markers."""
    return MARKER in (name or "")


def categorize_many(names: List[str]) -> List[str]:
    """Each name's own category (by_name): the database's `names.category`."""
    cache: Dict[str, str] = {}
    out = []
    for n in names:
        c = cache.get(n)
        if c is None:
            c = cache[n] = by_name(n)
        out.append(c)
    return out


# aten ops (the CPU op tree, or a PyTorch profiler trace) whose category is
# the op's own, as TraceLens's categorizer does it; any other op takes its
# kernels' category
ATEN_CATEGORY = [
    (
        GEMM,
        re.compile(
            r"^aten::(mm|addmm|bmm|baddbmm|addbmm|matmul|linear|_scaled_mm|_grouped_mm|"
            r"_scaled_grouped_mm|einsum|tensordot)$"
        ),
    ),
    (
        ATTENTION,
        re.compile(
            r"scaled_dot_product|flash_attention|efficient_attention|"
            r"_flash_attention|unified_attention|attention"
        ),
    ),
    (NORM, re.compile(r"^aten::(native_)?(layer_norm|group_norm|batch_norm|rms_norm|_fused_rms_norm)|rms_norm")),
    (MOE, re.compile(r"moe")),
    (
        CONV,
        re.compile(
            r"^aten::(_?convolution(_mode)?|conv[123]d|conv_transpose[123]d|"
            r"miopen_convolution\w*|thnn_conv\w*|slow_conv\w*)$"
        ),
    ),
    (LOSS, re.compile(r"^aten::(cross_entropy_loss|nll_loss\w*|binary_cross_entropy(_with_logits)?)$")),
]


def op_category(op: Optional[str]) -> Optional[str]:
    """The category an op name alone decides (aten GEMMs, attention, norms,
    MoE ops; registered ops named `namespace::op` only, never a module class
    such as `DeepseekV4FlashMLAAttention`), or None to fall back to its
    kernels' categories."""
    if not op or "::" not in op:
        return None
    for cat, pat in ATEN_CATEGORY:
        if pat.search(op):
            return cat
    return None
