// Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
// Whether the record files were written. Header-only, shared by the platform tools and the
// recorders they include.
//
// A record is written with fwrite on the path that records it, and no call there checks its
// result: a check per record would cost every launch. stdio keeps a stream's error once a
// write to it failed (a full disk, a quota, a file-size limit), so the check is made where the
// files are flushed and closed. A file whose write failed is noted once, with the system's
// reason, said once on stderr, and listed in meta.json (`write_errors`): the counts there are
// of records made, and say nothing of what reached the disk.
#pragma once

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <string>

namespace io_check
{
inline std::mutex& m      = *new std::mutex();  // leaked, as the tools' globals are
inline auto&       failed = *new std::map<std::string, std::string>();  // file -> the first reason

inline void
note(const char* name, int err)
{
    std::lock_guard<std::mutex> lk(m);
    if(failed.count(name)) return;
    failed[name] = err ? std::strerror(err) : "write failed";
    std::fprintf(stderr, "[ruppell] writing %s failed (%s): its records are incomplete\n", name,
                 failed[name].c_str());
}

// Flush a record file; false, and the file noted, when the flush or a write before it failed.
inline bool
flush(FILE* f, const char* name)
{
    if(!f) return true;
    errno = 0;
    if(std::fflush(f) == 0 && !std::ferror(f)) return true;
    note(name, errno);
    return false;
}

// Close a record file and clear the pointer; false, and the file noted, when a write to it
// failed or the close did.
inline bool
close(FILE*& f, const char* name)
{
    if(!f) return true;
    errno        = 0;
    const bool e = std::ferror(f) != 0;
    const bool c = std::fclose(f) != 0;
    f            = nullptr;
    if(!e && !c) return true;
    note(name, errno);
    return false;
}

inline size_t
count()
{
    std::lock_guard<std::mutex> lk(m);
    return failed.size();
}

// The files whose writes failed, as a JSON object: {"dispatch.bin": "No space left on device"}.
inline std::string
meta_json()
{
    std::lock_guard<std::mutex> lk(m);
    std::string                 s = "{";
    for(const auto& kv : failed)
    {
        if(s.size() > 1) s += ", ";
        s += "\"" + kv.first + "\": \"";
        for(char c : kv.second)
            if(c != '"' && c != '\\' && (unsigned char) c >= 0x20) s += c;
        s += "\"";
    }
    return s + "}";
}
}  // namespace io_check
