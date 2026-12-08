# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What a run checks of its operator environment before it starts: the checkout's ``.env`` and the kernel-agent env
file loaded under the shell's own variables, the LLM credentials and endpoints, and the gateway's model catalog.

``hyperloom optimize`` and ``hyperloom-multibranch`` both run these, so they live below either entry point.
"""
