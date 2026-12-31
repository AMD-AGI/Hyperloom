// Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
// The ROCm profiler SDK a tool runs under, held against the one it was built against.
//
// The tool reads the SDK's structs as its headers laid them out at compile time, so:
// - under another major version the structs are another ABI's: the tool does not register;
// - under a minor version ruppell has not been run on, it traces and says so (meta.json "sdk_tested");
// - under a tested version other than the one it was built against, it traces and says which two.
//
// A version is the SDK's own encoding, 10000 * major + 100 * minor + patch, as rocprofiler_configure
// receives it and ROCPROFILER_VERSION gives it. No SDK header is needed here, so the rule is tested
// without one.
#pragma once
#include <cstdint>
#include <cstdio>
#include <string>

namespace sdk_version
{
// The SDK versions ruppell has been run on, as 100 * major + minor.
constexpr uint32_t TESTED[] = {100, 101, 103, 104};

enum class verdict
{
    tested,       // run on before, and the one the tool was built against (to the minor)
    other_minor,  // run on before, but the tool was built against another minor
    untested,     // the same major, a minor ruppell has not been run on
    other_abi,    // another major: do not register
};

inline uint32_t
major_minor(uint32_t version)
{
    return (version / 10000) * 100 + (version % 10000) / 100;
}

inline std::string
text(uint32_t version)
{
    char buf[40];
    std::snprintf(buf, sizeof(buf), "%u.%u.%u", version / 10000, (version % 10000) / 100, version % 100);
    return buf;
}

inline verdict
judge(uint32_t running, uint32_t built)
{
    if(running / 10000 != built / 10000) return verdict::other_abi;
    bool known = false;
    for(uint32_t t : TESTED)
        if(t == major_minor(running)) known = true;
    if(!known) return verdict::untested;
    return major_minor(running) == major_minor(built) ? verdict::tested : verdict::other_minor;
}

// The line the tool prints once per process for a verdict that needs one; empty for `tested`.
inline std::string
line(verdict v, uint32_t running, uint32_t built)
{
    const std::string r = text(running), b = text(built);
    switch(v)
    {
        case verdict::other_abi:
            return "[ruppell] the profiler SDK here is " + r + " and this tool was built against " + b +
                   ", another ABI: not tracing (build the tool where it runs)";
        case verdict::untested:
            return "[ruppell] the profiler SDK here is " + r +
                   ", a version ruppell has not been run on: tracing, untested (meta.json says so)";
        case verdict::other_minor:
            return "[ruppell] the profiler SDK here is " + r + " and this tool was built against " + b +
                   ": tracing; build the tool where it runs";
        case verdict::tested: break;
    }
    return "";
}
}  // namespace sdk_version
