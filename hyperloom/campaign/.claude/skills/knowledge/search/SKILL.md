---
name: search
description: "Look something up in the knowledge packages registered with Arbor (KernelForge's knowledge base, the curated KernelForge pages Arbor carries for the kernels and hardware skills, Arbor's notes, and the sources the internal tree registers beside them, one of them only in a campaign that opts in), each at a pinned version, and get a few cited snippets or one cited section, never whole pages. Use before writing or tuning a kernel, when pricing a direction, when a dossier part needs a fact about an op, a language, AITER, the hardware or a model's layer, or to find what is known about a technique."
metadata:
  arbor:
    modes: [use]
    chapters: [map.discover, map.measure, map.directions, iterate, round_end]
---

# Searching the knowledge packages

Knowledge pages are long. A page you read stays in your context for the rest of your turn, whatever you needed from
it. So you search them through one command, and get back a few hundred tokens with citations.

**Do not read knowledge pages directly** (the cache, and the curated KernelForge pages under
`knowledge/kernelforge/`). Use the verbs below; `get` gives you the exact text a citation names. While this skill
is loaded, `Read` is denied on the cache and on those pages, and every call is logged.

**Cite what you use.** A fact you take from `find`, `get` or `ask` keeps its citation where you write it down: a
dossier part, a ledger FACT, your DONE line. Cite it exactly as the command gave it, with its pin, never a page's
path alone. `arbor.dossier.check` resolves every citation in a dossier against the pinned sources.

## The verbs

```bash
python3 -m arbor.knowledge find "fused moe tile selection on gfx950"     # cited snippets, about 500 tokens
python3 -m arbor.knowledge ask "how does AITER choose a fused MoE tile on gfx950, and what if the table misses?"
python3 -m arbor.knowledge get "kernelforge@951ff6706fad:src/kernelforge/knowledge/…/fused_moe.md#L40-72"
python3 -m arbor.knowledge list                                           # the sources, their pins and trust
```

| Verb | Use it when | It returns |
| --- | --- | --- |
| `find "<question>"` | you want to know whether anything covers it, and where | up to 8 hits: source, trust, page and section, a citation, a short snippet |
| `ask "<question>"` | the answer needs several sections read and put together | a reader's answer (up to 1,200 characters) with up to 6 claims, each a citation and its verbatim quote, checked against the page; what the sources do not say |
| `get <citation>` | you need the exact text a hit points to: a table row, a code snippet, a number | those lines, up to 4,000 characters, with a citation to read on |

- **Narrow a `find` or an `ask`:** `--source kernelforge` (repeatable, after the question),
  `--scope kernels|hardware|languages|methods|serving|architecture|techniques`.
- **`ask` costs a reader's call** (tens of seconds). Use `find` first; the same question at the same pins is answered
  from a cache.
- **A budget per iteration:** 12 `find`, 4 `ask`, 6 `get`, and each of the dossier's chapters has that budget to
  itself, so the dossier's four chapters can make four times that between them. Past it, a call is refused (exit
  3); work from what you have, and write down what is missing for the next iteration. A call that fails (a citation that names no page) takes nothing of it.
- **Write the question as you would say it**, with the op, the instruction or the error's words: the search is by words,
  so `"MFMA 32x32 bf16 throughput"` finds more than `"how fast is matrix math"`.

## Which source answers what

`list` shows this campaign's sources: every registry entry that applies to its target and that its config does not
`exclude`, plus the opt-in entries (optional private sources, configured on the internal tree) that `knowledge.opt_in` names and that apply to its
target, or that `knowledge.sources` names. A `knowledge.sources` list replaces the default set; the `opt_in` entries
still join beside it, and `exclude` still wins. `--source` takes only this campaign's sources.

| You need | Search |
| --- | --- |
| what a layer computes, which form it takes, what must stay numerically equal, and which techniques apply to it; how a technique is done on CDNA3 or CDNA4; what a symptom means | `--source <id>` of an opt-in source the campaign has (`list` shows it, with its description): an optional private source, configured on the internal tree. A pattern page's candidate techniques are the next lookup, by id |
| AITER's operators, tuning tables and knobs; KernelForge's worked examples | `--source kernelforge`, `--source kernels-reference` |
| a device number | `--source hardware-reference`, and what this node measured before any page |

No page prices a direction: a number in one was measured elsewhere. Price from part 7 and the hardware skill.

## Weighing what comes back

Each hit carries its source's trust, most trusted first:
1. **`measured`:** what was measured on the hardware (a dossier's measured parts, numbers measured on the node).
   Prefer it to everything below.
2. **`vendor`:** AMD's own documents and the ISA.
3. **`curated`:** KernelForge's knowledge base and the curated pages Arbor carries from it; an opt-in source, where the campaign has
   one. A page that states its own `confidence`: below `verified`, it reports what its sources say, and names them.
4. **`community`.**
5. **`technique-only`:** a source whose pages are about another vendor's GPUs, where the campaign has one. The
   technique may transfer to CDNA; its numbers, instructions and tile sizes do not.

When two sources disagree, say so and cite both.

**A `CORRECTION:` line** under a hit, a `get` or an `ask` reply means a line there is known to be wrong (the kernels
skill's `reference/STALE.md` lists them: 304 CUs, LDS sizes and HBM bandwidth that are MI300X's, not gfx950's). Use
the correction, never the line it corrects.

## When a lookup is owed

A kernel lane can be seeded to owe lookups (its section of your program says "A lookup is owed"): before a stage that
builds a design, and after a stage has failed twice. Search first, then put what you used in that STAGE line's
evidence:

    STAGE: {..., "evidence": {"artifacts": [...], "knowledge": ["<citation>", ...]}}

- **Nothing covers it:** write `"knowledge": ["none: <what you searched>"]`. That is a result, and it is accepted.
- **The harness checks the log of your calls:** a call made since the lookup became owed, and every citation one a
  call returned. A STAGE line that owes a lookup and does not pay is refused, and is not an attempt at the gate.

## Citing

A citation (`<source>@<pin>:<path>#L<start>-<end>`) names the exact version read. Cite it in your DONE line, a
ledger FACT's evidence, or a dossier part, wherever the fact is used.
