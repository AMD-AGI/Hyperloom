// Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
// What a tool library is, for the Python package that binds it and for the launch that starts it.
//
// RUPPELL_TOOL_ABI numbers the C API the tool exports (the `extern "C"` functions of tool.cpp)
// as python/ruppell/_lib.py binds it. It moves when a function is added or removed, or
// when one changes its arguments, its result or its meaning; _lib.ABI moves with it, in the same commit.
// A package and a library with different numbers refuse each other.
//
// The version and the commit are the tree's the library was built from (runtime/build.sh passes them).
//
// All three are one string in the library's data, RUPPELL_TOOL_MARK, which ruppell_build() returns
// and `ruppell run` reads from the file before anything loads it.
#pragma once

#define RUPPELL_TOOL_ABI 1

#ifndef RUPPELL_TOOL_VERSION
#define RUPPELL_TOOL_VERSION "unknown"
#endif
#ifndef RUPPELL_TOOL_COMMIT
#define RUPPELL_TOOL_COMMIT "unknown"
#endif

#define RUPPELL_TOOL_STR2(x) #x
#define RUPPELL_TOOL_STR(x) RUPPELL_TOOL_STR2(x)
#define RUPPELL_TOOL_MARK                                                                                   \
    "@(#)ruppell-tool abi=" RUPPELL_TOOL_STR(RUPPELL_TOOL_ABI) " version=" RUPPELL_TOOL_VERSION " commit=" \
        RUPPELL_TOOL_COMMIT
// The same as meta.json carries it ("tool"): what wrote a process's records.
#define RUPPELL_TOOL_JSON                                                                                     \
    "{\"abi\": " RUPPELL_TOOL_STR(RUPPELL_TOOL_ABI) ", \"version\": \"" RUPPELL_TOOL_VERSION "\", \"commit\": \"" \
        RUPPELL_TOOL_COMMIT "\"}"

// The definitions, for the one source file of each tool library that holds its C API.
#ifdef RUPPELL_TOOL_INFO_IMPL
extern "C" {
int
ruppell_abi()
{
    return RUPPELL_TOOL_ABI;
}

// The mark: "@(#)ruppell-tool abi=N version=X.Y.Z commit=SHA".
const char*
ruppell_build()
{
    return RUPPELL_TOOL_MARK;
}
}
#endif
