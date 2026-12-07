# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""``optimize`` tells the outer sandbox what to bind, out of the flags it was given."""

from __future__ import annotations

from pathlib import Path

from hyperloom.inference_optimizer.cli import reexec_roots


def _argv(tmp_path: Path, *extra: str) -> list[str]:
    return [
        "optimize",
        "--framework",
        "custom",
        "--framework-path",
        str(tmp_path / "optimization"),
        "--model",
        str(tmp_path / "weights"),
        *extra,
    ]


def _workspace(tmp_path: Path) -> Path:
    for name in ("optimization", "weights", "benchmark", "script-dir", "model-venv"):
        (tmp_path / name).mkdir()
    return tmp_path


def test_the_framework_tree_is_writable_and_the_model_is_read_only(tmp_path):
    _workspace(tmp_path)

    roots = reexec_roots(_argv(tmp_path))

    assert (tmp_path / "optimization").resolve() in roots.writable
    assert (tmp_path / "weights").resolve() in roots.readonly


def test_a_declared_write_boundary_is_writable_in_the_outer_sandbox_too(tmp_path):
    """A boundary naming a path outside the framework tree would otherwise be writable as far
    as Hyperloom is concerned and refused by the sandbox around it."""
    _workspace(tmp_path)
    elsewhere = tmp_path / "declared"
    elsewhere.mkdir()

    roots = reexec_roots(_argv(tmp_path, "--allowed-write-path", str(elsewhere)))

    assert elsewhere.resolve() in roots.writable


def test_declared_extra_read_paths_are_bound_read_only(tmp_path):
    """The same declaration the specialist sandbox reads, so the outer sandbox needs no
    knowledge of any workspace's layout to find what a benchmark reads from outside it."""
    _workspace(tmp_path)

    roots = reexec_roots(
        _argv(
            tmp_path,
            "--allowed-write-path",
            str(tmp_path / "optimization"),
            "--extra-read-path",
            str(tmp_path / "script-dir"),
            "--extra-read-path",
            str(tmp_path / "model-venv"),
        )
    )

    assert (tmp_path / "script-dir").resolve() in roots.readonly
    assert (tmp_path / "model-venv").resolve() in roots.readonly


def test_a_declared_path_that_does_not_exist_is_left_to_the_launch_to_report(tmp_path):
    """Binding it would create it; the strict parse inside the sandbox refuses it by name."""
    _workspace(tmp_path)

    roots = reexec_roots(_argv(tmp_path, "--allowed-write-path", str(tmp_path / "absent")))

    assert (tmp_path / "absent").resolve() not in roots.writable


def test_another_subcommand_declares_nothing(tmp_path):
    assert reexec_roots(["status"]).writable == ()


def test_a_command_line_that_will_not_parse_declares_nothing():
    """A flag given no value aborts the parse here; the strict parse inside the sandbox is
    what reports it, so this must not guess at roots from a half-read command line."""
    assert reexec_roots(["optimize", "--model"]).writable == ()


def test_an_unrecognised_flag_does_not_stop_the_rest_being_read(tmp_path):
    """parse_known_args keeps going, so a flag this function has not heard of -- one added to
    the parser later -- does not silently drop every root the sandbox needs."""
    _workspace(tmp_path)

    roots = reexec_roots(_argv(tmp_path, "--not-a-flag"))

    assert (tmp_path / "optimization").resolve() in roots.writable


def test_a_declared_module_file_survives_being_turned_into_sandbox_roots(tmp_path, monkeypatch):
    """The seam the unit tests either side of it missed: this file checked what reexec_roots
    derives, and the reexec tests checked what _declare_roots does with a directory. A
    boundary that names one module produces a FILE as a writable root, and creating it as a
    directory raised FileExistsError before `optimize` could start -- so the write boundary
    and HYPERLOOM_REEXEC=bwrap could never be used together, which is the documented
    single-script launch."""
    from hyperloom.common.reexec import READONLY_ENV, WRITABLE_ENV, _declare_roots, verify_bindings

    _workspace(tmp_path)
    module = tmp_path / "optimization" / "model_run_opt.py"
    module.write_text("def apply(model):\n    return model\n", encoding="utf-8")
    monkeypatch.delenv(WRITABLE_ENV, raising=False)
    monkeypatch.delenv(READONLY_ENV, raising=False)

    roots = reexec_roots(_argv(tmp_path, "--allowed-write-path", str(module)))
    writable, readonly = _declare_roots(roots)
    verify_bindings(writable=writable, readonly=readonly)

    assert module.resolve() in writable
    assert module.is_file()


def _args_file(tmp_path, name: str, body: str):
    path = tmp_path / name
    path.write_text(body, encoding="utf-8")
    return path


def test_an_argument_file_is_bound_so_the_process_inside_can_read_it_too(tmp_path):
    """The outer process expands @file to derive these roots and then re-executes; the inner
    one expands it again from inside the sandbox. Unbound, that fails with a bare "No such
    file or directory" naming a path that plainly exists outside."""
    _workspace(tmp_path)
    args_file = _args_file(tmp_path, "launch.args", f"--allowed-write-path\n{tmp_path / 'optimization'}\n")

    roots = reexec_roots(["optimize", f"@{args_file}", *_argv(tmp_path)[1:]])

    assert args_file.resolve() in roots.readonly


def test_an_argument_file_naming_another_is_followed(tmp_path):
    """argparse expands recursively, so every file in the chain is read inside the sandbox."""
    _workspace(tmp_path)
    inner = _args_file(tmp_path, "inner.args", f"--allowed-write-path\n{tmp_path / 'optimization'}\n")
    outer = _args_file(tmp_path, "launch.args", f"@{inner}\n")

    roots = reexec_roots(["optimize", f"@{outer}", *_argv(tmp_path)[1:]])

    assert {outer.resolve(), inner.resolve()} <= set(roots.readonly)


def test_an_argument_file_that_names_itself_declares_nothing_rather_than_crashing(tmp_path):
    """argparse expands @file without a depth limit, so a self-reference raises RecursionError
    during the parse -- before any root can be derived. The parse inside the sandbox hits the
    same input and is where the operator should hear about it, so this must return rather than
    let a RecursionError traceback escape the launch."""
    _workspace(tmp_path)
    looping = tmp_path / "launch.args"
    looping.write_text(f"@{looping}\n", encoding="utf-8")

    roots = reexec_roots(["optimize", f"@{looping}", *_argv(tmp_path)[1:]])

    assert roots.writable == () and roots.readonly == ()
