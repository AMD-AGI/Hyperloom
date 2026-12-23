#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# An operator's launch file for a llama.cpp session: pass it as --reference-script.
# It is read, never run. The bench lifts the one line that starts the server, with every flag fixed in its text.
# The runner sets the model file, the host, the port and the alias every round, so the line leaves them out.
llama-server -ngl 99 -fa on -np 1 -c 32768 --jinja
