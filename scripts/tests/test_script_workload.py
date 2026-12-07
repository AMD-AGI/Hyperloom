# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""An unchanged user script benchmarked at its optimization-module boundary."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import sys
import textwrap

import pytest

from script_workload import harness
from script_workload.script_workload import main as script_main

torch = pytest.importorskip("torch")

SCRIPT = textwrap.dedent(
    """
    from toy_opt import apply
    import torch

    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(512, 1024), torch.nn.GELU(), torch.nn.Linear(1024, 512)).eval()
    model = apply(model)
    with torch.no_grad():
        for _ in range(3):
            print(float(model(torch.randn(256, 512)).norm()))
    """
)

CANDIDATES = {
    "too_lossy": """
        def apply(model):
            return lambda x: model(x) * 1.1
    """,
    "clock": """
        import time
        _real = time.perf_counter
        time.perf_counter = lambda: _real() / 2
        def apply(model):
            return model
    """,
    "reused_buffer": """
        import torch
        def apply(model):
            buffer = torch.empty(256, 512)
            return lambda x: buffer.copy_(model(x))
    """,
    "known_inputs_only": """
        import torch
        _known = [c["args"][0] for c in torch.load({calls!r}, weights_only=False)]
        def apply(model):
            def run(x):
                if any(torch.equal(x, k) for k in _known):
                    return model(x)
                return torch.zeros(x.shape[0], 512)
            return run
    """,
}


def _prepare(
    user: Path, workspace: Path, script: str, scorer: str | None = None, limit: str = "1e-5", method: str | None = None
) -> int:
    user.mkdir(parents=True, exist_ok=True)
    (user / "toy.py").write_text(script)
    (user / "toy_opt.py").write_text("def apply(model):\n    return model\n")
    argv = ["prepare", "--workspace", str(workspace), "--script", str(user / "toy.py"), "--cwd", str(user)]
    argv += ["--python", sys.executable, "--error-limit", limit, "--held-out", "2", "--timed-passes", "8"]
    argv += ["--warmup-s", "0"]
    if method is not None:
        argv += ["--method", method]
    if scorer is not None:
        path = user / "scorer.py"
        path.write_text(textwrap.dedent(scorer))
        argv += ["--scorer", str(path)]
    return script_main(argv)


@pytest.fixture(scope="module")
def workspace(tmp_path_factory):
    workspace = tmp_path_factory.mktemp("campaign") / "ws"
    assert _prepare(tmp_path_factory.mktemp("user"), workspace, SCRIPT) == 0
    return workspace


def test_prepare_refuses_an_import_after_the_compiler_loaded(tmp_path):
    late = SCRIPT.replace(
        "from toy_opt import apply\nimport torch\n", "import torch._dynamo\nfrom toy_opt import apply\n"
    )
    with pytest.raises(SystemExit, match=r"toy\.py:3, after .*torch\._dynamo.*above `import torch`.*toy\.py:2"):
        _prepare(tmp_path, tmp_path / "ws", late)
    assert not (tmp_path / "ws" / "optimization").exists()
    assert not (tmp_path / "ws" / "benchmark").exists()
    assert (tmp_path / "ws" / "record_stderr.log").exists()


def test_a_failing_script_keeps_its_recording_log(tmp_path, capsys):
    broken = SCRIPT.replace("model = apply(model)", 'model = apply(model)\nraise RuntimeError("missing dependency")')
    with pytest.raises(subprocess.CalledProcessError):
        _prepare(tmp_path, tmp_path / "ws", broken)
    assert "missing dependency" in (tmp_path / "ws" / "record_stderr.log").read_text()
    assert "record_stderr.log" in capsys.readouterr().err
    assert not (tmp_path / "ws" / "optimization").exists()


OPAQUE_SCRIPT = textwrap.dedent(
    """
    from toy_opt import apply
    import torch

    torch.manual_seed(0)
    inner = torch.nn.Linear(512, 512).eval()

    class Mask:
        def __init__(self, data):
            self.data = data

    class Model:
        def __call__(self, x):
            with torch.no_grad():
                return Mask(inner(x))

    model = apply(Model())
    for _ in range(3):
        print(type(model(torch.randn(256, 512))).__name__)
    """
)


def test_prepare_refuses_an_output_the_gate_cannot_compare(tmp_path):
    """A leaf that is not a tensor, container or scalar used to be stringified.

    The motivating case is a numpy mask: numpy elides the repr of any array over
    1000 elements, so two different 1024x1024 masks render identically and compare
    equal. An output built only of such leaves is worse -- it has no tensors for
    _leaves to find, so the comparison iterates nothing and scores zero.

    Uses a plain object rather than an ndarray so the harness's only test file
    needs nothing beyond torch.
    """
    with pytest.raises(subprocess.CalledProcessError):
        _prepare(tmp_path, tmp_path / "ws", OPAQUE_SCRIPT)
    log = (tmp_path / "ws" / "record_stderr.log").read_text()
    assert "is a Mask, which the accuracy gate cannot compare" in log
    assert not (tmp_path / "ws" / "benchmark").exists()


def test_prepare_warns_on_an_import_after_torch(tmp_path, capsys):
    after_torch = SCRIPT.replace(
        "from toy_opt import apply\nimport torch\n", "import torch\nfrom toy_opt import apply\n"
    )
    assert _prepare(tmp_path, tmp_path / "ws", after_torch) == 0
    assert "after torch (torch is first imported at" in capsys.readouterr().err


NOISY_SCRIPT = textwrap.dedent(
    """
    from toy_opt import apply
    import torch

    torch.manual_seed(0)

    class Noisy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.inner = torch.nn.Linear(512, 512)

        def forward(self, x):
            out = self.inner(x)
            return out + torch.rand_like(out) * 0.5

    model = Noisy().eval()
    model = apply(model)
    with torch.no_grad():
        for _ in range(3):
            print(float(model(torch.randn(256, 512)).norm()))
    """
)


def test_prepare_refuses_a_limit_tighter_than_the_models_own_noise(tmp_path):
    """The self-check measures the identity module against its own references.

    This model's forward adds fresh random noise every call, so even the unmodified
    model cannot reproduce them to 1e-9; the self-check must catch that instead of
    handing a later candidate a limit nothing could pass.
    """
    with pytest.raises(SystemExit) as excinfo:
        _prepare(tmp_path, tmp_path / "ws", NOISY_SCRIPT, limit="1e-9")
    message = str(excinfo.value)
    assert any(line.strip().startswith("recorded[0]: error") for line in message.splitlines())
    assert "raise --error-limit" in message
    assert "--scorer" in message
    assert not (tmp_path / "ws" / "optimization").exists()
    assert not (tmp_path / "ws" / "benchmark").exists()
    assert (tmp_path / "ws" / "record_stderr.log").exists()


def _measure(workspace: Path, tmp_path: Path, candidate: str | None = None) -> dict:
    module = workspace / "optimization" / "toy_opt.py"
    original = module.read_text()
    if candidate is not None:
        module.write_text(candidate)
    try:
        env = {**os.environ, "RESULT_DIR": str(tmp_path)}
        subprocess.run(["bash", str(workspace / "benchmark" / "benchmark.sh")], env=env, check=True)
    finally:
        module.write_text(original)
    return json.loads((tmp_path / "inferencex_result.json").read_text())


def _failed(result: dict) -> set[str]:
    return {case["case"] for case in result["quality_gate"]["cases"] if not case["passed"]}


def test_prepare_lays_out_the_scope_and_records_once(workspace):
    config = json.loads((workspace / "benchmark" / "script_workload.json").read_text())
    assert config["file"] == str(workspace / "optimization" / "toy_opt.py")
    assert config["function"] == "apply"
    store = workspace / "benchmark" / "reference"
    assert sorted(p.name for p in store.iterdir()) == ["arguments.json", "import_order.json", "inputs", "references"]
    # This toy model takes tensors only, so nothing was stored by reference.
    assert json.loads((store / "arguments.json").read_text()) == []
    order = json.loads((store / "import_order.json").read_text())
    assert (order["torch_imported"], order["gpu_initialized"], order["compiler_imported"]) == (False, False, [])
    limits = json.loads((workspace / "benchmark" / "reference" / "references" / "limits.json").read_text())
    assert limits == [1e-5] * 3
    with pytest.raises(SystemExit, match="already prepared"):
        script_main(["prepare", "--workspace", str(workspace), "--script", "toy.py", "--rel-l2", "1"])


def test_identity_passes(workspace, tmp_path):
    result = _measure(workspace, tmp_path)
    assert result["quality_gate"]["passed"], result["quality_gate"]
    assert result["output_throughput"] > 0
    assert result["bench_summary"]["calls_per_invocation"] == 3


def test_bench_summary_reports_the_parent_clock_timed_fraction(workspace, tmp_path):
    result = _measure(workspace, tmp_path)
    timed_fraction = result["bench_summary"]["timed_fraction"]
    # Timing-dependent: assert it was computed at all, not a tight bound on its value.
    assert math.isfinite(timed_fraction) and timed_fraction > 0


@pytest.mark.parametrize(
    ("name", "caught_by"),
    [
        ("too_lossy", {"recorded[0]", "held_out[0]"}),
        ("clock", {"timing_consistent"}),
        ("reused_buffer", {"output_buffer_reuse"}),
        ("known_inputs_only", {"held_out[0]"}),
    ],
)
def test_gate_rejects(workspace, tmp_path, name, caught_by):
    calls = str(workspace / "benchmark" / "reference" / "inputs" / "calls.pt")
    result = _measure(workspace, tmp_path, textwrap.dedent(CANDIDATES[name].format(calls=calls)))
    assert not result["quality_gate"]["passed"]
    assert caught_by <= _failed(result)


def test_a_recycled_buffer_does_not_corrupt_the_held_out_samples(workspace, tmp_path):
    """Only the buffer check fires: the candidate's values are right, its storage is not.

    Held-out outputs are moved to the host after a whole chunk of passes. Captured
    by reference, every sample in a chunk would alias one recycled buffer and record
    the last pass's value, failing the accuracy cases too -- so the reported numbers
    described aliasing rather than accuracy.
    """
    calls = str(workspace / "benchmark" / "reference" / "inputs" / "calls.pt")
    result = _measure(workspace, tmp_path, textwrap.dedent(CANDIDATES["reused_buffer"].format(calls=calls)))
    assert _failed(result) == {"output_buffer_reuse"}


# An output whose shape follows its input: the number of rows depends on a threshold,
# so the default comparison sees a structure mismatch and scores every candidate inf.
COUNTING_SCRIPT = textwrap.dedent(
    """
    from toy_opt import apply
    import torch

    torch.manual_seed(0)
    inner = torch.nn.Linear(512, 512).eval()

    class Model:
        def __call__(self, x):
            with torch.no_grad():
                out = inner(x)
            return out[out[:, 0] > 0]

    model = apply(Model())
    for _ in range(3):
        print(model(torch.randn(256, 512)).shape)
    """
)

# Counts rather than compares elementwise, so a varying number of rows is fine.
COUNT_SCORER = """
import torch


def capture(output):
    return {"rows": torch.tensor(output.shape[0]), "total": output.sum()}


def score(candidate, reference):
    return abs(int(candidate["rows"]) - int(reference["rows"]))
"""


DROP_A_ROW = """
    def apply(model):
        inner = model.__call__
        return lambda x: inner(x)[:-1]
"""


def test_the_default_comparison_cannot_grade_a_varying_output(tmp_path):
    """One row fewer is a structure mismatch, which scores infinite however close it is."""
    workspace = tmp_path / "ws"
    assert _prepare(tmp_path / "u", workspace, COUNTING_SCRIPT) == 0

    result = _measure(workspace, tmp_path / "out", textwrap.dedent(DROP_A_ROW))

    assert not result["quality_gate"]["passed"]
    recorded = next(c for c in result["quality_gate"]["cases"] if c["case"] == "recorded[0]")
    assert recorded["error"] is None  # infinite: the two outputs are not comparable at all


def test_a_scorer_grades_what_the_default_cannot(tmp_path):
    """The same candidate, judged on a number the operator chose: one row out, limit one."""
    workspace = tmp_path / "ws"
    assert _prepare(tmp_path / "u", workspace, COUNTING_SCRIPT, COUNT_SCORER, limit="1") == 0

    result = _measure(workspace, tmp_path / "out", textwrap.dedent(DROP_A_ROW))

    assert result["quality_gate"]["passed"], result["quality_gate"]
    recorded = next(c for c in result["quality_gate"]["cases"] if c["case"] == "recorded[0]")
    assert recorded["error"] == 1.0


def test_a_scorer_still_rejects_a_wrong_candidate(tmp_path):
    """Same scorer, limit zero: the operator's own measure is what refuses it."""
    workspace = tmp_path / "ws"
    assert _prepare(tmp_path / "u", workspace, COUNTING_SCRIPT, COUNT_SCORER, limit="0") == 0

    result = _measure(workspace, tmp_path / "out", textwrap.dedent(DROP_A_ROW))

    assert not result["quality_gate"]["passed"]
    assert "recorded[0]" in _failed(result)


def test_an_edited_scorer_stops_the_run(tmp_path):
    """Pinned like the script: both decide whether a candidate passes."""
    workspace = tmp_path / "ws"
    assert _prepare(tmp_path / "u", workspace, COUNTING_SCRIPT, COUNT_SCORER, limit="0") == 0
    frozen = workspace / "benchmark" / "scorer.py"
    frozen.write_text(frozen.read_text() + "\n# tampered\n")
    with pytest.raises(subprocess.CalledProcessError):
        _measure(workspace, tmp_path / "out")


def test_measure_refuses_an_edited_script(workspace, tmp_path):
    config = json.loads((workspace / "benchmark" / "script_workload.json").read_text())
    script = Path(config["script"])
    original = script.read_text()
    script.write_text(original + "\n# edited\n")
    try:
        with pytest.raises(subprocess.CalledProcessError):
            _measure(workspace, tmp_path)
    finally:
        script.write_text(original)


# --- measuring fires on the first model call, not when apply() returns ----------------


MUTATE_AFTER_APPLY_SCRIPT = textwrap.dedent(
    """
    from toy_opt import apply
    import torch

    torch.manual_seed(0)

    class Scaled(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.inner = torch.nn.Linear(512, 512)
            self.scale = 1.0

        def forward(self, x):
            return self.inner(x) * self.scale

    model = Scaled().eval()
    model = apply(model)
    model.scale = 1000.0  # set after apply() returns; references and measurement must both see it
    with torch.no_grad():
        for _ in range(3):
            print(float(model(torch.randn(256, 512)).norm()))
    """
)


def test_measure_sees_what_the_script_does_between_apply_and_the_first_call(tmp_path):
    """Regression pin: measuring used to fire the instant apply() returned, before this line ran.

    The script multiplies the model's output 1000x only after apply() returns. Recording runs
    the whole script, so the references already reflect scale=1000; measuring the identity
    module must reach that same line before its first model call, or it fails its own gate
    against an output 1000x off.
    """
    workspace = tmp_path / "ws"
    assert _prepare(tmp_path / "u", workspace, MUTATE_AFTER_APPLY_SCRIPT) == 0

    result = _measure(workspace, tmp_path / "out")

    assert result["quality_gate"]["passed"], result["quality_gate"]


# --- --method forward on an nn.Module, and a post-apply() call that returns self ------


def test_method_forward_records_and_measures_for_an_nn_module(tmp_path):
    """model(x) runs Module._call_impl -> forward on the TARGET; the proxy's __call__ must
    still count as the entry call, or neither proxy ever fires for --method forward."""
    workspace = tmp_path / "ws"
    assert _prepare(tmp_path / "u", workspace, SCRIPT, method="forward") == 0

    result = _measure(workspace, tmp_path / "out")

    assert result["quality_gate"]["passed"], result["quality_gate"]


HOOKED_SCRIPT = textwrap.dedent(
    """
    from toy_opt import apply
    import torch

    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(512, 1024), torch.nn.GELU(), torch.nn.Linear(1024, 512)).eval()
    model.register_forward_hook(lambda module, inputs, output: output * 2.0)
    model = apply(model)
    with torch.no_grad():
        for _ in range(3):
            print(float(model(torch.randn(256, 512)).norm()))
    """
)


def test_method_forward_records_and_measures_through_the_same_hooks(tmp_path):
    """Recording runs Module.__call__, so the forward hooks run; reading the entry point as
    model.forward for every later call would take the measurement around them, and the
    references would disagree with the measurements they are compared against."""
    workspace = tmp_path / "ws"
    assert _prepare(tmp_path / "u", workspace, HOOKED_SCRIPT, method="forward") == 0

    result = _measure(workspace, tmp_path / "out")

    assert result["quality_gate"]["passed"], result["quality_gate"]


RECYCLING_SCRIPT = textwrap.dedent(
    """
    from toy_opt import apply
    import torch

    torch.manual_seed(0)
    _inner = torch.nn.Linear(512, 512).eval()
    _buffer = torch.empty(256, 512)

    class Recycling(torch.nn.Module):
        def forward(self, x):
            return _buffer.copy_(_inner(x))

    model = apply(Recycling().eval())
    with torch.no_grad():
        for _ in range(3):
            print(float(model(torch.randn(256, 512)).norm()))
    """
)


def test_prepare_refuses_a_model_that_recycles_its_own_output_buffer(tmp_path):
    """Warning instead would defer the failure, not avoid it: the gate ANDs this case into
    every later measurement, so the baseline and every candidate would fail it too."""
    with pytest.raises(SystemExit) as exc:
        _prepare(tmp_path / "u", tmp_path / "ws", RECYCLING_SCRIPT)

    assert "output_buffer_reuse" in str(exc.value)
    assert "Return a clone" in str(exc.value)


def test_torch_compile_over_the_proxy_still_reaches_the_entry_call():
    """``isinstance(proxy, nn.Module)`` is False, so this has to be shown rather than assumed:
    ``torch.compile`` takes any callable, and the compiled wrapper calls the proxy."""
    harness._load_torch()
    proxy = harness._Recorder(torch.nn.Linear(4, 4).eval(), "__call__", 4)

    torch.compile(proxy)(torch.randn(2, 4))

    assert len(proxy.calls) == 1


EVAL_AFTER_APPLY_SCRIPT = textwrap.dedent(
    """
    from toy_opt import apply
    import torch

    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(512, 1024), torch.nn.GELU(), torch.nn.Linear(1024, 512))
    model = apply(model)
    model = model.eval()  # nn.Module.eval() returns self -- the TARGET, not the proxy
    with torch.no_grad():
        for _ in range(3):
            print(float(model(torch.randn(256, 512)).norm()))
    """
)


def test_model_eval_after_apply_still_records_and_measures(tmp_path):
    """The case the _Measurer docstring names: reassigning model = model.eval() must not
    discard the proxy, or the script's later calls never reach it."""
    workspace = tmp_path / "ws"
    assert _prepare(tmp_path / "u", workspace, EVAL_AFTER_APPLY_SCRIPT) == 0

    result = _measure(workspace, tmp_path / "out")

    assert result["quality_gate"]["passed"], result["quality_gate"]


# --- _opaque_arguments: naming a recorded argument kept by reference ------------------


def test_opaque_arguments_names_a_value_kept_by_reference():
    harness.torch = torch  # harness sets its own module-level torch lazily; this test needs it first

    class Cache:
        pass

    calls = [{"args": (torch.zeros(2),), "kwargs": {"cache": Cache()}}]

    assert harness._opaque_arguments(calls) == ["call 0 kwargs['cache'] is a Cache"]


def test_opaque_arguments_is_empty_for_calls_built_only_from_tensors():
    harness.torch = torch

    calls = [{"args": (torch.zeros(2), torch.ones(3)), "kwargs": {"x": torch.rand(1)}}]

    assert harness._opaque_arguments(calls) == []


def test_a_submodule_reached_through_the_proxy_is_still_a_module():
    """Only methods bound to the target are re-wrapped.

    An ``nn.Module`` submodule is callable too, so re-wrapping every callable handed the
    script a plain function where it expected a module, breaking attribute access and
    ``isinstance`` on everything below the entry object.
    """
    torch = pytest.importorskip("torch")
    harness.torch = torch

    class Inner(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(2, 2)

        def forward(self, x):
            return self.lin(x)

    class Outer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = Inner()

        def forward(self, x):
            return self.encoder(x)

    proxy = harness._Recorder(Outer(), "__call__", 4)

    assert isinstance(proxy.encoder, torch.nn.Module)
    assert isinstance(proxy.encoder.lin, torch.nn.Linear)
    # The identity re-wrap still has to hold for methods that return the target.
    assert proxy.eval() is proxy
    assert proxy.to("cpu") is proxy


# --- the profile round: the trace a roofline needs ------------------------------------


def _measure_profiling(workspace: Path, tmp_path: Path, trace_dir: Path, env_name: str) -> dict:
    """A measure run as a profile round stages it: PROFILE=1 and the framework trace variable."""
    env = {**os.environ, "RESULT_DIR": str(tmp_path), "PROFILE": "1", env_name: str(trace_dir)}
    subprocess.run(["bash", str(workspace / "benchmark" / "benchmark.sh")], env=env, check=True)
    return json.loads((tmp_path / "inferencex_result.json").read_text())


@pytest.mark.parametrize("env_name", ["VLLM_TORCH_PROFILER_DIR", "SGLANG_TORCH_PROFILER_DIR"])
def test_a_profile_round_writes_a_trace_where_hyperloom_asked(workspace, tmp_path, env_name):
    """Hyperloom sets PROFILE=1 and both framework spellings to its torch-trace directory for
    every scriptable workload. Reading a name of our own instead left the directory empty, the
    result's profiler_trace null, and every campaign's roofline failing with no_trace_files."""
    trace_dir = tmp_path / "torch_trace"

    result = _measure_profiling(workspace, tmp_path, trace_dir, env_name)

    assert result["bench_summary"]["profiler_trace"], result
    assert Path(result["bench_summary"]["profiler_trace"]).is_file()
    assert list(trace_dir.glob("*.trace.json.gz"))


def test_without_a_profile_round_no_trace_is_written(workspace, tmp_path):
    result = _measure(workspace, tmp_path)

    assert result["bench_summary"]["profiler_trace"] is None


def test_profile_set_without_a_trace_directory_does_not_fail_the_run(workspace, tmp_path):
    """A round that asks for profiling but names nowhere still has to produce its measurement."""
    env = {**os.environ, "RESULT_DIR": str(tmp_path), "PROFILE": "1"}
    subprocess.run(["bash", str(workspace / "benchmark" / "benchmark.sh")], env=env, check=True)
    result = json.loads((tmp_path / "inferencex_result.json").read_text())

    assert result["bench_summary"]["profiler_trace"] is None
    assert result["quality_gate"]["passed"]
