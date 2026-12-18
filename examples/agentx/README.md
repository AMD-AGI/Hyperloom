# agentx

An example of a provider of recipes: the bench, the contracts a launch and a result are written in, and the
recipes.

The bench starts a server from a launch, sends it a workload and reports what it measured. A session measures
on it, and it can be used alone, with no session.

The package is here, as the folder `inference_suite/`, with its tests. Its name as a program imports it,
`inference_suite`, is what it was, and the wheel carries it under that name, so an install sees no difference.
A source checkout finds it here by one rule, in `hyperloom_common.checkout`, which the installer and the tools
follow.

`recorded/` holds the recorded answers that the bench's tests read. No wheel carries it.
