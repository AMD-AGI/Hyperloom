# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Bind a single frontend compilation or launch to compiler-emitted assembly."""

from __future__ import annotations

import ast
import hashlib
import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

from hyperloom_common.rocm import rocm_root
from kernelforge.kernel_backends.assembly.compiler import AssemblyError, _validate_source
from kernelforge.kernel_backends.assembly.flydsl import with_assembly


@contextmanager
def _flydsl_environment(values: dict[str, str]):
    previous = {key: os.environ.get(key) for key in values}
    try:
        os.environ.update(values)
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _capture_environment(directory: Path):
    return _flydsl_environment(
        {
            "FLYDSL_DUMP_IR": "1",
            "FLYDSL_DUMP_DIR": str(directory / "dump"),
            "FLYDSL_RUNTIME_CACHE_DIR": str(directory / "cache"),
        }
    )


_FLYDSL_ASSEMBLY = "kernelforge.kernel_backends.assembly.capture import FlyDSLAssembly"
_HIP_ASSEMBLY = "kernelforge.kernel_backends.assembly.hip_source import HIPAssembly"
# (module of a from-import, None for a plain import; imported name) -> (suffix the call adds to the bound name, adapter)
_COMPILE_IMPORTS = {
    (None, "flydsl.compiler"): (".compile", _FLYDSL_ASSEMBLY),
    ("flydsl", "compiler"): (".compile", _FLYDSL_ASSEMBLY),
    ("flydsl.compiler", "compile"): ("", _FLYDSL_ASSEMBLY),
    (None, "kernelforge.kernel_backends.assembly.hip_source"): (".compile_hip", _HIP_ASSEMBLY),
    ("kernelforge.kernel_backends.assembly.hip_source", "compile_hip"): ("", _HIP_ASSEMBLY),
}


def _header_end(tree: ast.Module) -> int:
    insertion = 0
    for node in tree.body:
        if (
            isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)
        ) or (isinstance(node, ast.ImportFrom) and node.module == "__future__"):
            insertion = node.end_lineno
        else:
            break
    return insertion


def bind_compile(source: str, assembly: str, target: str, *, export: bool) -> str:
    """Mechanically wrap one direct compile call, preserving its arguments and launcher."""
    tree = ast.parse(source)
    compilers = {
        ((alias.asname or alias.name) + suffix, adapter)
        for node in tree.body
        if isinstance(node, (ast.Import, ast.ImportFrom))
        for alias in node.names
        for form, (suffix, adapter) in _COMPILE_IMPORTS.items()
        if form == (getattr(node, "module", None), alias.name)
    }
    calls = [
        (node.func, adapter)
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        for name, adapter in compilers
        if ast.unparse(node.func) == name
    ]
    launches = [node for node in ast.walk(tree) if isinstance(node, ast.Call) and isinstance(node.func, ast.Subscript)]
    if len(calls) == 1:
        function, adapter = calls[0]
        replacement = "_forge_assembly"
    elif not compilers and len(launches) == 1:
        function = launches[0].func.value
        adapter = "kernelforge.kernel_backends.assembly.triton import TritonAssembly"
        replacement = f"_forge_assembly({ast.unparse(function)})"
    else:
        raise AssemblyError(
            "automatic assembly capture requires one direct FlyDSL compile call or one Triton/Gluon kernel[grid](...) "
            "launch, or one compile_hip call; extract a single compiled specialization first"
        )
    if "_forge_assembly" in source:
        raise AssemblyError("reserved assembly binding name already exists; use a fresh source workspace")
    lines = source.encode("utf-8").splitlines(keepends=True)
    start = sum(map(len, lines[: function.lineno - 1])) + function.col_offset
    end = sum(map(len, lines[: function.end_lineno - 1])) + function.end_col_offset
    data = source.encode("utf-8")
    data = data[:start] + replacement.encode("utf-8") + data[end:]
    # Preserve the module docstring and future imports, including their line positions.
    insertion = _header_end(tree)
    lines = data.decode("utf-8").splitlines(keepends=True)
    binding = (
        f"\nfrom {adapter} as _forge_assembly_type\n"
        f"_forge_assembly = _forge_assembly_type(__file__, {assembly!r}, {target!r}, export={export!r})\n\n"
    )
    return "".join(lines[:insertion]) + binding + "".join(lines[insertion:])


def _fingerprint(compiled) -> str:
    source_ir = compiled._keepalive.source_ir
    if source_ir is None:
        raise AssemblyError(
            "FlyDSL returned a compiled artifact without its source IR (FlyDSL >= 0.3.4.1 does not keep it "
            "in the disk cache); the specialization must be compiled fresh to be fingerprinted"
        )
    from flydsl._mlir import ir
    from flydsl.compiler.jit_function import _create_mlir_context

    with _create_mlir_context(), ir.Location.unknown():
        module = ir.Module.parse(source_ir)
        normalized = module.operation.get_asm(enable_debug_info=False)
    return hashlib.sha256(normalized.encode()).hexdigest()


class FlyDSLAssembly:
    """Export or rebuild one specialization at its original compile boundary.

    Normal execution always rebuilds the selected assembly without a frontend fallback.
    Keep this outside timing and graph capture.
    """

    def __init__(self, module: str, assembly: str, target: str, *, export: bool = False):
        self.source = Path(module).resolve().parent / assembly
        self.manifest = self.source.with_suffix(self.source.suffix + ".json")
        self.target = target
        self.export = export

    def __call__(self, *args, **kwargs):
        import flydsl.compiler as flyc

        if self.export:
            with tempfile.TemporaryDirectory(prefix="forge-flydsl-capture-") as scratch:
                directory = Path(scratch)
                with _capture_environment(directory):
                    compiled = flyc.compile(*args, **kwargs)
                fingerprint = _fingerprint(compiled)
                sources = list((directory / "dump").rglob("*_final_isa.s"))
                if self.manifest.exists():
                    self._check(fingerprint)
                    return compiled
                if len(sources) != 1:
                    raise AssemblyError("capture requires exactly one fresh compiler ISA dump; no cached/guessed seed")
                source = sources[0].read_text(encoding="utf-8")
                _validate_source(source, self.target)
                self.source.write_text(source, encoding="utf-8")
                self.manifest.write_text(
                    json.dumps(
                        {
                            "schema_version": 1,
                            "frontend": "flydsl",
                            "gpu_target": self.target,
                            "source_ir_sha256": fingerprint,
                            "compiler_assembly_sha256": hashlib.sha256(source.encode()).hexdigest(),
                        },
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )
                return compiled

        # A disk-cache hit carries no source IR on FlyDSL >= 0.3.4.1, and the source baseline has
        # already cached this specialization. FlyDSL < 0.5.0 pins a function's cache directory at
        # its first compile, but reads the enable flag on every compile.
        with _flydsl_environment({"FLYDSL_RUNTIME_ENABLE_CACHE": "0"}):
            compiled = flyc.compile(*args, **kwargs)
        self._check(_fingerprint(compiled))
        return with_assembly(
            compiled,
            self.source,
            gpu_target=self.target,
            toolchain_dir=Path(rocm_root()) / "llvm/bin",
        )

    def _check(self, fingerprint: str) -> None:
        manifest = json.loads(self.manifest.read_text(encoding="utf-8"))
        if (
            manifest.get("schema_version") != 1
            or manifest.get("gpu_target") != self.target
            or manifest.get("source_ir_sha256") != fingerprint
        ):
            raise AssemblyError(
                "assembly binding does not match this compiled specialization; start a separate campaign"
            )
