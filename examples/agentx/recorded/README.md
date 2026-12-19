# recorded

The recorded answers the bench's tests read, one folder a source.

| Folder | What is recorded |
| --- | --- |
| `inferencex/` | InferenceX's configs, recipes and golden curves, and what its code answered for them |
| `sglang/` | the SGLang cookbook: deployment configs, launches and pages |
| `vllm_recipes/` | responses of the vLLM recipes site |
| `atom/` | ATOM's benchmark catalogs and recipe pages |
| `llamacpp/` | the `--help` text of one build of llama-server |
| `loom/` | the `--help=all` text of one build of loom-serve |
| `mlperf_agentic_smoke/` | a result summary and scores as the MLPerf endpoint tool writes them, from one smoke test |

They are the tests' inputs. The readers of the recipe sources, the checks of a server's flags and the mapping
of the MLPerf endpoint tool's output into a result are tested against them, with no network. A change to a file
here changes what those tests hold.

No wheel carries them, and no code outside the tests reads them. The bench's tests and three files of the
program's tests find this folder from the root of the checkout, through one helper
(`inference_suite/tests/recorded.py`).

The licence and the copyright of each file are in `REUSE.toml` at the root of the repository. Six of the folders
have an entry of their own there; the seventh is under the repository's default.
