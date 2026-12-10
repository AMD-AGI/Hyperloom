# `hyperloom.orchestration`

Keeps work that needs a GPU apart from work that does not.

- **Why:** most of a campaign's time is an agent thinking and editing, which needs no GPU. A measurement needs
  one, for a short time. Run together, a GPU sits idle through every turn of the agent.
- **What belongs here:**
  - the measurement as a job: a request for a GPU slot, what runs in it, and what comes back;
  - the pool of GPU slots, and the queue of requests for them;
  - where each kind of work runs: an agent's turn on a CPU node, a measurement on a GPU node.
- **What does not:** the bench and the gate that judge a measurement. Those are the engine's.

## Where to read first

| In | What is there |
| --- | --- |
| `hyperloom-1.0/src/hyperloom/sandbox/`, `hyperloom-1.0/src/hyperloom/contracts/` | 1.x's pool of cards and its sandboxes |
| `hyperloom-1.0/src/hyperloom/measure/` | 1.x's measurement backend |
| `hyperloom-1.0/src/inference_suite/` | 1.x's base launch and one measured round |

## Status

Empty. Nothing is built.
