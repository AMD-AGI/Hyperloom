# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Offline test of the SGLang adapter's plumbing (no GPU, no SGLang).

    PYTHONPATH=python python3 tests/test_sglang_adapter_offline.py

A fake `sglang` package with the scheduler's, model runner's and graph runners'
signatures at the pin (v0.5.22): the scheduler is patched when imported, the model
side when the scheduler builds its worker, and a scheduler whose signatures differ is
left alone. A batch's step marker on the forward's stream, on the schedulers up to v1.0.0 and
the later ones. Step fields from fake ScheduleBatches: kinds, context lengths, the
fingerprint's independence of request order, and the startup requests' names. The
server warmup's request gets its id only on the warmup thread.
"""

import contextlib
import os
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
PY = os.path.join(HERE, "..", "python")

SCHEDULER = """
class Scheduler:
    def init_model_worker(self): pass
    def get_next_batch_to_run(self, running_batch, last_batch): pass
    def run_batch(self, batch, pp_proxy_tensors=None): pass
    def process_batch_result(self, batch, result): pass
    def launch_batch_sample_if_needed(self, batch_result, cur_batch): pass
    def on_idle(self): pass
    def event_loop_normal(self): pass
    def event_loop_overlap(self): pass
    def release_host_resources(self) -> None: pass
"""

MODEL_RUNNER = """
class ModelRunner:
    def load_model(self): pass
    def alloc_memory_pool(self, memory_pool_config=None): pass
    def init_attention_backends(self): pass
    def init_cuda_graphs(self, capture_decode_cuda_graph=True): pass
"""

DECODE = """
class DecodeCudaGraphRunner:
    def capture(self) -> None: pass
    def capture_one_shape(self, size, forward, stream_idx=None): pass
"""

PREFILL = """
class PrefillCudaGraphRunner:
    def capture(self) -> None: pass
    def capture_one_shape(self, size, *, prefix_num_chunks=0): pass
"""

BREAKABLE = """
class BreakableCUDAGraphCapture:
    def _begin_new_segment(self) -> None: pass
"""

HTTP = """
import requests
def _execute_server_warmup(server_args):
    return requests.post("http://x/generate", json={"text": "The capital city of France is"})
# as at the pin: the posting function is a default argument, bound at import
def _wait_and_warmup(server_args, launch_callback=None, execute_warmup_func=_execute_server_warmup):
    return execute_warmup_func(server_args)
"""

COMM = """
class CustomAllReduceV2:
    def custom_all_reduce(self, input): return input
"""

CUSTOM_OP = "def _profiling(): return False"

REQUESTS = """
def post(url, *args, **kwargs):
    return kwargs.get("json")
"""

CHILD = """
import sys, threading
import ruppell.adapters.sglang as a
a.register()
import sglang.srt.managers.scheduler as s
print("patched", getattr(s.Scheduler, "_ruppell_patched", False))
s.Scheduler().init_model_worker()
import sglang.srt.model_executor.model_runner as mr
print("model_side", a._state["model_side"])
import sglang.srt.utils.custom_op as ops
print("ops dispatched", ops._profiling())
import sglang.srt.model_executor.runner.decode_cuda_graph_runner as d
print("decode", getattr(d.DecodeCudaGraphRunner, "_ruppell_patched", False))
import sglang.srt.entrypoints.http_server as h
print("warmup", h._wait_and_warmup(None).get("rid"))
import requests
print("other", requests.post("http://x/generate", json={"text": "hi"}).get("rid"))
import sglang.srt.distributed.device_communicators.custom_all_reduce_v2 as car
print("collective", getattr(car.CustomAllReduceV2.custom_all_reduce, "_ruppell_collective", False))
"""


def write(root, rel, src):
    path = os.path.join(root, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    d = os.path.dirname(path)
    while d.startswith(root) and d != root:
        init = os.path.join(d, "__init__.py")
        if not os.path.exists(init):
            open(init, "w").close()
        d = os.path.dirname(d)
    with open(path, "w") as f:
        f.write(textwrap.dedent(src))


def fake_sglang(root, scheduler_src):
    write(root, "sglang/srt/managers/scheduler.py", scheduler_src)
    write(root, "sglang/srt/model_executor/model_runner.py", MODEL_RUNNER)
    write(root, "sglang/srt/model_executor/runner/decode_cuda_graph_runner.py", DECODE)
    write(root, "sglang/srt/model_executor/runner/prefill_cuda_graph_runner.py", PREFILL)
    write(
        root, "sglang/srt/model_executor/runner_backend_utils/breakable_cuda_graph/breakable_cuda_graph.py", BREAKABLE
    )
    write(root, "sglang/srt/entrypoints/http_server.py", HTTP)
    write(root, "sglang/srt/distributed/device_communicators/custom_all_reduce_v2.py", COMM)
    write(root, "sglang/srt/utils/custom_op.py", CUSTOM_OP)
    with open(os.path.join(root, "requests.py"), "w") as f:
        f.write(textwrap.dedent(REQUESTS))


def run_child(root, flag="1"):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([PY, root]), RUPPELL_SGLANG=flag)
    r = subprocess.run([sys.executable, "-c", CHILD], env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return r.stdout, r.stderr


class NS:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class Mode:
    def __init__(self, name):
        self.name = name

    def is_extend(self):
        return self.name in ("EXTEND", "MIXED")

    def is_mixed(self):
        return self.name == "MIXED"

    def is_decode(self):
        return self.name == "DECODE"

    def is_prebuilt(self):
        return self.name == "PREBUILT"


class Spec:
    def __init__(self, none=True):
        self._none = none

    def is_none(self):
        return self._none


def batch(mode, rids, ext=None, pre=None, seq=None, spec=None):
    reqs = [NS(rid=r, origin_input_ids=[0] * 10, output_ids=[0] * 2) for r in rids]
    return NS(
        reqs=reqs,
        forward_mode=Mode(mode),
        extend_lens=ext,
        prefix_lens=pre,
        seq_lens_cpu=seq,
        spec_algorithm=spec or Spec(),
    )


def marker_streams():
    import ruppell
    from ruppell.adapters import sglang as adapter

    begun = []
    ruppell.step_begin = lambda sid, stream=None, **fields: begun.append(stream)
    adapter._scope = lambda name: contextlib.nullcontext()
    adapter._state.update(mode=adapter.ACTIVE, draft_tokens=0)
    later = SCHEDULER.replace("    def launch_batch_sample_if_needed(self, batch_result, cur_batch): pass\n", "")
    for source, attributes, want in (
        (SCHEDULER, {"enable_overlap": True}, "forward"),
        (SCHEDULER, {"enable_overlap": False}, None),  # the current stream
        (later, {}, "forward"),
    ):
        module = {}
        exec(source, module)
        adapter.patch_scheduler(NS(**module))
        scheduler = module["Scheduler"]()
        scheduler.__dict__.update(attributes, forward_stream="forward")
        adapter._state["open"] = None
        scheduler.run_batch(batch("DECODE", ["a"]))
        assert begun == [want], (attributes, begun)
        begun.clear()


def main():
    with tempfile.TemporaryDirectory() as tmp:
        good = os.path.join(tmp, "good")
        fake_sglang(good, SCHEDULER)
        out, err = run_child(good)
        for want in (
            "patched True",
            "model_side True",
            "ops dispatched True",
            "decode True",
            "warmup ruppell-warmup-",
            "other None",
            "collective True",
        ):
            assert want in out, (want, out, err)
        out, _ = run_child(good, flag="0")
        assert "patched False" in out and "warmup None" in out, out

        bad = os.path.join(tmp, "bad")
        fake_sglang(bad, SCHEDULER.replace("def run_batch(self, batch,", "def run_batch(self, forward_batch,"))
        out_dir = os.path.join(tmp, "run")
        os.environ["RUPPELL_OUT"] = out_dir
        out, err = run_child(bad)
        assert "patched False" in out and "NOT active" in err and "run_batch" in err, (out, err)

        # an adapter that does not attach switches the process's kernel records off and tells the run why
        notes = [n for n in os.listdir(out_dir) if n.startswith("adapter_not_active-")]
        assert len(notes) == 1 and "kernel records are switched off" in err, (notes, err)
        import json as _json

        note = _json.loads(Path(out_dir, notes[0]).read_text())
        assert note["adapter"] == "sglang" and any("run_batch" in p for p in note["problems"]), note
        del os.environ["RUPPELL_OUT"]

    sys.path.insert(0, PY)
    marker_streams()
    from ruppell.adapters.sglang import attention_dp, held_fields, startup_kind, step_fields

    # what the scheduler holds beside the batch it runs: its queue, and its running batch's requests that
    # are not in this step (a prefill batch runs alone); nothing when the scheduler has neither attribute
    decoding = batch("DECODE", ["a", "b", "c"])
    sched = NS(waiting_queue=[object(), object()], running_batch=decoding)
    assert held_fields(sched, decoding) == {"queued_requests": 2, "paused_requests": 0}
    assert held_fields(sched, batch("EXTEND", ["d"])) == {"queued_requests": 2, "paused_requests": 3}
    mixed = NS(reqs=decoding.reqs[:2] + batch("EXTEND", ["d"]).reqs)
    assert held_fields(sched, mixed) == {"queued_requests": 2, "paused_requests": 1}
    assert held_fields(NS(waiting_queue=[], running_batch=batch("IDLE", [])), batch("IDLE", [])) == {
        "queued_requests": 0,
        "paused_requests": 0,
    }
    assert held_fields(NS(), decoding) == {}

    # data-parallel attention: its width from SGLang's parallel context, which raises on a name it lacks
    class NoSuchName:
        def __getattr__(self, name):
            raise RuntimeError(f"parallel name {name!r} has not been written in this process")

    assert attention_dp(NS(attn_dp_size=4)) == 4 and attention_dp(NS(attn_dp_size=1)) == 1
    assert attention_dp(NoSuchName()) == 1 and attention_dp(NS(attn_dp_size=None)) == 1

    pre = step_fields(batch("EXTEND", ["b", "a"], ext=[500, 20], pre=[0, 100], seq=[500, 120]))
    assert pre["kind"] == "prefill" and pre["rows"] == 520 and pre["running_requests"] == 2, pre
    assert pre["context_lengths"] == [120, 500] and pre["spec_rows"] == 0, pre  # sorted by request id
    dec = step_fields(batch("DECODE", ["a", "b"], ext=[500, 20], seq=[121, 501]))
    assert dec["kind"] == "decode" and dec["rows"] == 2 and dec["context_lengths"] == [121, 501], dec
    swapped = step_fields(batch("DECODE", ["b", "a"], ext=[20, 500], seq=[501, 121]))
    assert swapped["fingerprint"] == dec["fingerprint"] and swapped["context_lengths"] == dec["context_lengths"]
    cached = step_fields(batch("EXTEND", ["a"], ext=[1], pre=[499]))  # all but one token of the prompt was cached
    assert cached["kind"] == "prefill", cached
    mix = step_fields(batch("MIXED", ["a", "c"], ext=[1, 300], pre=[120, 0]))
    assert mix["kind"] == "mixed" and mix["rows"] == 301 and mix["context_lengths"] == [121, 300], mix
    nolens = step_fields(batch("DECODE", ["a"], seq=None))  # spec-v2 overlap: seq_lens_cpu unset
    assert nolens["context_lengths"] == [12], nolens
    spec = step_fields(batch("DECODE", ["a", "b"], seq=[121, 501], spec=Spec(none=False)), draft_tokens=3)
    assert spec["kind"] == "decode" and spec["rows"] == 8 and spec["spec_rows"] == 6, spec
    idle = step_fields(batch("IDLE", []))
    assert idle["kind"] == "empty" and idle["running_requests"] == 0 and idle["rows"] == 0, idle
    assert startup_kind(batch("EXTEND", ["ruppell-warmup-7-1"])) == "server_warmup"
    assert startup_kind(batch("DECODE", ["HEALTH_CHECK_x"])) == "health_check"
    assert startup_kind(batch("DECODE", ["ruppell-warmup-7-1", "a"])) is None

    # SGLang's own detailed step label: the same string as
    # build_step_span_name with build_detailed_annotation_suffix on the forward's batch, parsed by
    # TraceLens's pattern (054c15a annotation_utils.py:45-48)
    import re

    def agg(nqs, nkvs):
        return sum(nqs), sum(nkvs), sum(q * q for q in nqs), sum(q * k for q, k in zip(nqs, nkvs))

    def sglang_label(stage, bs, ext_seq=None, ext_prefix=None, seq=None, nq=1):
        # sglang v0.5.22 utils/profile_utils.py:462-500 and model_executor/step_span_utils.py:75-140
        if stage in ("DECODE", "VERIFY"):
            sq, sk, sqsq, sqsk = agg([nq] * len(seq), seq)
            return f"step[{stage} bs={bs} g_sq={sq} g_sqsq={sqsq} g_sqsk={sqsk} g_sk={sk}]"
        if stage == "EXTEND":
            sq, sk, sqsq, sqsk = agg(ext_seq, [p + q for p, q in zip(ext_prefix, ext_seq)])
            return f"step[EXTEND bs={bs} toks={sum(ext_seq)} c_sq={sq} c_sqsq={sqsq} c_sqsk={sqsk} c_sk={sk}]"
        c = [(q, p + q) for p, q in zip(ext_prefix, ext_seq) if q != 1]
        g = [(q, p + q) for p, q in zip(ext_prefix, ext_seq) if q == 1]
        cs, gs = agg(*zip(*c)) if c else (0,) * 4, agg(*zip(*g)) if g else (0,) * 4
        return (
            f"step[MIXED bs={bs} c={len(c)} g={len(g)} c_sq={cs[0]} c_sk={cs[1]} c_sqsq={cs[2]} c_sqsk={cs[3]} "
            f"g_sq={gs[0]} g_sk={gs[1]} g_sqsq={gs[2]} g_sqsk={gs[3]}]"
        )

    tl = re.compile(r"step\[(?:EXTEND|DECODE|MIXED|(?:TARGET_)?VERIFY)\b[^\]]*sqsq=\d+[^\]]*\]", re.IGNORECASE)
    # the label sums over requests, so ruppell's sorting by request id does not change it
    want = {
        "pre": sglang_label("EXTEND", 2, ext_seq=[500, 20], ext_prefix=[0, 100]),
        "dec": sglang_label("DECODE", 2, seq=[121, 501]),
        "mix": sglang_label("MIXED", 2, ext_seq=[1, 300], ext_prefix=[120, 0]),
        "spec": sglang_label("VERIFY", 2, seq=[121, 501], nq=4),
    }
    for name, f in (("pre", pre), ("dec", dec), ("mix", mix), ("spec", spec)):
        assert f["annotation"] == want[name], (name, f["annotation"], want[name])
        assert tl.fullmatch(f["annotation"]), f["annotation"]
    assert pre["annotation"] == "step[EXTEND bs=2 toks=520 c_sq=520 c_sqsq=250400 c_sqsk=252400 c_sk=620]", pre
    assert spec["annotation"] == "step[VERIFY bs=2 g_sq=8 g_sqsq=32 g_sqsk=2488 g_sk=622]", spec
    assert "annotation" not in idle, idle
    print("sglang adapter offline tests: OK")


if __name__ == "__main__":
    main()
