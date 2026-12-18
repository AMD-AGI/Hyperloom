# launch

An operator's launch file: what `--reference-script` takes. A session starts from it when no recipe source knows
the server, or when the operator wants the session to start from a launch of their own.

| File | What it is |
| --- | --- |
| `llama-server.sh` | A reference launch script for a llama.cpp session: the `llama-server` line with every flag fixed in its text |

The bench reads such a file and never runs it. It lifts the one line that starts the server and the literal
exports. The runner sets the model file, the host, the port and the alias every round, so a script may leave
them out, and the ones it names are dropped. A flag that the built server's own `--help` does not list is
refused before the server starts.

[Write the reference launch script](../../../docs/how-to/framework-from-checkout.md#write-the-reference-launch-script)
shows the session that uses this file, and
[Base launch](../../../docs/reference/inference-suite.md#base-launch) has the rules every such file follows.

A test of the bench holds the example three ways (`inference_suite/tests/test_example_launch.py`): the bench's
own reader parses it, every flag it names is in the recorded help of the server
([`../recorded/llamacpp/`](../recorded/README.md)), and the how-to page shows the same line. No wheel carries
the file.
