"""A pytest plugin for the kernel_check mode of bench.sh: the torch profiler records every GPU kernel the test session
runs, and the trace is written to ``$HL_KERNEL_TRACE`` when the session ends (``parse_log.py kernels`` reads it).
Loaded with ``-p kernel_timing`` from the directory the tests run in."""

import os

_profiler = None


def pytest_sessionstart(session):
    global _profiler
    from torch.profiler import ProfilerActivity, profile

    _profiler = profile(activities=[ProfilerActivity.CUDA])
    _profiler.__enter__()


def pytest_sessionfinish(session, exitstatus):
    import torch

    torch.cuda.synchronize()
    _profiler.__exit__(None, None, None)
    _profiler.export_chrome_trace(os.environ["HL_KERNEL_TRACE"])
