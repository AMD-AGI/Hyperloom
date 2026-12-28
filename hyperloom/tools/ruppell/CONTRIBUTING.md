# Contributing to ruppell

Thanks for your interest in contributing.

## Reporting issues

Use [GitHub Issues](https://github.com/AMD-AGI/Hyperloom/issues) to report bugs or request features. Include a clear description, the steps to
reproduce, and your environment: OS, GPU, ROCm version, Python and PyTorch versions, the serving framework if
any, and the ruppell commit (`git rev-parse HEAD`, or the `.commit` file of a copied tree).

For security issues, do **not** open a public issue: see [SECURITY.md](SECURITY.md).

## Build and test

```bash
bash runtime/build.sh                                                 # the tool libraries (QUICKSTART.md, "Build")
pip install torch --index-url https://download.pytorch.org/whl/cpu    # any torch from 2.13; a CPU build is enough
pip install -e '.[test]'                                              # numpy, duckdb, pyarrow, yaml, reuse
python3 tests/run_offline.py                                          # every offline test, no GPU
reuse lint                                                            # every file's license
python3 scripts/add_headers.py --check                                # every source file's AMD notice
```

The offline tests need no GPU. The GPU probe programs and the viewer checks are listed in
[`tests/README.md`](tests/README.md).

## Pull request workflow

1. Fork the repository and create a branch from `main`:
   ```bash
   git checkout -b feature/short-description
   ```
2. Make your change, one change per commit. Add tests and update the docs when behavior changes. The rules for
   working on this repository are in [`AGENTS.md`](AGENTS.md).
3. A new source file starts with the AMD notice (`python3 scripts/add_headers.py --apply` writes it); third-party
   code keeps its own notice and is listed in [`THIRD_PARTY.md`](THIRD_PARTY.md).
4. Open a pull request against `main`. Describe *what* changed and *why*; link any related issue.
5. The `headers` check (`.github/workflows/headers.yml`) must pass, and a code owner
   ([`.github/CODEOWNERS`](.github/CODEOWNERS)) reviews the change.

By opening a pull request, you agree that your contribution is licensed under the terms in [LICENSE](LICENSE).

## External contributors

This repository is part of the AMD-AGI organization. Non-AMD contributors need admin approval before being added
as collaborators; a pull request from a fork needs no access.
