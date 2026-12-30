# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The native build store: compiled outputs of a component's patched C++ tree, built once per key and signed.

``key`` names a build by exactly its inputs, ``record`` is the signed manifest of one, ``trust`` signs and checks it,
``store`` keeps entries and blobs and holds the lock that coalesces concurrent builds of one key, ``config`` finds the
store and its trust in a process's environment, ``needs`` names the builds a compiled environment needs and ``laying``
proves the ones a sheet names before a runner lays them. The service that makes the builds is
:mod:`hyperloom.measure.runner.native`.
"""
