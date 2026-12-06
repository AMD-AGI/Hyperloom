"""A pytest plugin for the kernel_check mode of bench.sh: the JAX profiler records every GPU kernel the test session
runs, into the trace directory ``$HL_KERNEL_TRACE`` (``parse_log.py kernels`` reads it). Loaded with
``-p kernel_timing`` from the directory the tests run in."""

import os


def pytest_sessionstart(session):
    import jax

    jax.profiler.start_trace(os.environ["HL_KERNEL_TRACE"])


def pytest_sessionfinish(session, exitstatus):
    import jax

    jax.effects_barrier()
    jax.profiler.stop_trace()
