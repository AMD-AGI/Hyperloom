// Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
// Host-only check of runtime/src/ranges.h, no GPU, no SDK:
//
//   g++ -std=c++17 -I runtime/src tests/probes/ranges_unit.cpp -o /tmp/ranges_unit -pthread && /tmp/ranges_unit
//
// Per-domain pops (a domain's pop closes that domain's innermost push, as NVTX keeps them),
// the RUPPELL_NVTX_DOMAINS filter (a filtered push is still matched by its pop, and writes
// nothing), start/end ranges across threads, marks, name interning, and the counts meta.json
// reports. Reads back ranges.bin and ranges.tsv.
#include "ranges.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <string>
#include <thread>
#include <vector>

static int failed = 0;

static void
check(bool ok, const char* what)
{
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if(!ok) ++failed;
}

int
main()
{
    char tmpl[] = "/tmp/ranges_unitXXXXXX";
    std::string dir = mkdtemp(tmpl);
    setenv("RUPPELL_NVTX", "1", 1);
    setenv("RUPPELL_NVTX_DOMAINS", "default, NCCL", 1);
    ranges::open(dir);
    check(ranges::enabled, "open: enabled with RUPPELL_NVTX=1");

    const uint64_t NCCL = 0x1000, OTHER = 0x2000;
    ranges::domain_created(NCCL, "NCCL");
    ranges::domain_created(OTHER, "other");
    ranges::attrs none;
    ranges::attrs pay{4096, 1, 7};

    // default "outer" [10, 100] holds NCCL "allreduce" [20, 30] and other "hidden" [40, 50];
    // the NCCL range is pushed inside a default one but popped by its own domain's pop
    ranges::push(0, ranges::intern(0, "outer"), none, 10, 1);
    ranges::push(0, ranges::intern(0, "inner"), none, 15, 1);
    ranges::push(NCCL, ranges::intern(NCCL, "allreduce"), pay, 20, 1);
    ranges::pop(0, 25, 1);     // closes "inner" (the default domain's innermost), not "allreduce"
    ranges::pop(NCCL, 30, 1);  // closes "allreduce"
    ranges::push(OTHER, ranges::intern(OTHER, "hidden"), none, 40, 1);  // domain filtered out
    ranges::pop(OTHER, 50, 1);
    ranges::pop(0, 100, 1);    // closes "outer"
    ranges::pop(0, 110, 1);    // nothing open: unmatched
    ranges::mark(ranges::intern(0, "tick"), none, 60, 1);
    ranges::mark(ranges::intern(OTHER, "dropped"), none, 61, 1);
    // a start range ended on another thread
    ranges::start(77, ranges::intern(0, "async\tname"), none, 70, 1);
    std::thread([] { ranges::end(77, 90, 2); }).join();
    ranges::end(78, 95, 2);    // never started: unmatched
    ranges::push(0, ranges::intern(0, "outer"), none, 200, 1);  // the same name again, still open

    check(ranges::n_ranges == 5, "five records: inner, allreduce, outer, tick, async");
    check(ranges::n_open == 1, "one range still open");
    check(ranges::n_unmatched == 2, "two unmatched ends (a pop and an end)");
    ranges::close();

    std::map<uint64_t, std::string> names;
    std::ifstream tsv(dir + "/ranges.tsv");
    for(std::string line; std::getline(tsv, line);)
    {
        auto t = line.find('\t');
        names[std::stoull(line.substr(0, t))] = line.substr(t + 1);
    }
    check(names.size() == 5, "five names: outer, inner, NCCL allreduce, tick, async (filtered ones not written)");
    check(names[1] == "default\touter" && names[3] == "NCCL\tallreduce", "names carry their domain");
    bool clean = false;
    for(auto& kv : names)
        if(kv.second == "default\tasync name") clean = true;
    check(clean, "a tab in a name is written as a space");

    std::vector<ruppell_range_rec> recs;
    std::ifstream bin(dir + "/ranges.bin", std::ios::binary);
    ruppell_range_rec r{};
    while(bin.read(reinterpret_cast<char*>(&r), sizeof(r))) recs.push_back(r);
    check(recs.size() == 5, "five records read back");
    auto find = [&](const char* n) -> ruppell_range_rec* {
        for(auto& x : recs)
            if(names[x.name].substr(names[x.name].find('\t') + 1) == n) return &x;
        return nullptr;
    };
    auto* in = find("inner");
    auto* ar = find("allreduce");
    auto* ou = find("outer");
    auto* tk = find("tick");
    auto* as = find("async name");
    check(in && in->t0 == 15 && in->t1 == 25 && in->depth == 1, "inner: 15..25, depth 1");
    check(ar && ar->t0 == 20 && ar->t1 == 30 && ar->depth == 2 && ar->payload == 4096 && ar->payload_type == 1 &&
              ar->category == 7,
          "allreduce: 20..30, depth 2, payload and category kept");
    check(ou && ou->t0 == 10 && ou->t1 == 100 && ou->depth == 0, "outer: 10..100, depth 0");
    check(tk && tk->kind == RUPPELL_RANGE_MARK && tk->t0 == 60 && tk->t1 == 60, "tick: a mark");
    check(as && as->kind == RUPPELL_RANGE_START && as->t0 == 70 && as->t1 == 90 && as->thread_id == 1 &&
              as->end_thread_id == 2,
          "async: started on thread 1, ended on thread 2");
    std::string meta = ranges::meta_json("test");
    check(meta.find("\"recorded\": 5") != std::string::npos && meta.find("\"open\": 1") != std::string::npos,
          "meta_json: recorded and open");
    std::printf("\n%s\n", failed ? "FAILED" : "all passed");
    return failed ? 1 : 0;
}
