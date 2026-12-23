# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The Inspector: a read-only web view of a live or finished ``hyperloom run`` session directory.

It reads the session through the readers of the modules that write it: the run's manifest, an observer handle on the
blackboard, the scheduler's decision log, the judge's log and the report. It masks secrets before anything leaves the
process, and serves a JSON API plus a Server-Sent Events stream. It never writes into the session directory.
"""
