# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The parts of ``arbor.component``: component mode's code, by subject.

``arbor/component.py`` stays one file, because a host reads that file's text without importing Arbor (the block's
keys, and the keys of ``component.bench_read``; arbor/tests/test_host_reads_text.py). What the file does not need
to hold itself lives here, a module a subject, and the file gives every name back: import from ``arbor.component``,
never from a part.
"""
