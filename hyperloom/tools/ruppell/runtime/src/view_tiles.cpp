// Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
// ruppell view: the timeline's hot path.
//
// A track's slices are sorted by start; their ends are not (kernels on a
// stream can overlap by a few hundred ns, ops nest). For a time range split
// into nb buckets, rv_bucketize sums each bucket's busy time (slices clipped
// to it), counts the slices that touch it, picks the category with the most
// time in it, and keeps its longest slice, so a zoomed-out view still shows a
// 589 ms all-reduce among a million 5 µs kernels. The caller passes max_dur
// (the track's longest slice) so the scan can start before t0.
//
// Built by runtime/build_view.sh; loaded by python/ruppell/view/native.py,
// which has a numpy twin of this function for tests and for hosts without a
// compiler.
#include <algorithm>
#include <cstdint>
#include <vector>

namespace
{
constexpr int NCAT = 16;
}

extern "C" {

// Returns the number of slices scanned, or -1 on bad arguments.
// Outputs (nb entries each): busy ns, count, top category, longest slice index (-1: none).
int64_t
rv_bucketize(const uint64_t* starts, const uint64_t* ends, const uint8_t* cats, int64_t n, uint64_t max_dur,
             uint64_t t0, uint64_t t1, int32_t nb, double* busy, uint32_t* count, uint8_t* topcat, int64_t* longest)
{
    if(nb <= 0 || t1 <= t0 || n < 0) return -1;
    const double width = double(t1 - t0) / nb;
    std::vector<double>   catns(size_t(nb) * NCAT, 0.0);
    std::vector<uint64_t> longest_dur(nb, 0);
    std::fill(busy, busy + nb, 0.0);
    std::fill(count, count + nb, 0u);
    std::fill(longest, longest + nb, int64_t(-1));
    const uint64_t lo_key = t0 > max_dur ? t0 - max_dur : 0;
    int64_t        i      = std::lower_bound(starts, starts + n, lo_key) - starts;
    int64_t        scanned = 0;
    for(; i < n && starts[i] < t1; ++i)
    {
        const uint64_t s = starts[i], e = ends[i];
        if(e <= t0) continue;
        ++scanned;
        // relative to t0: absolute ns (~1.8e18) lose ~256 ns as doubles
        const double cs = double(std::max(s, t0) - t0), ce = double(std::min(e, t1) - t0);
        int32_t b0 = int32_t(cs / width), b1 = int32_t((ce - 1) / width);
        b0 = std::clamp(b0, 0, nb - 1);
        b1 = std::clamp(b1, 0, nb - 1);
        const int cat = cats ? (cats[i] % NCAT) : 0;
        const uint64_t dur = e - s;
        for(int32_t b = b0; b <= b1; ++b)
        {
            const double bs = b * width, be = bs + width;
            const double ov = std::min(ce, be) - std::max(cs, bs);
            if(ov > 0)
            {
                busy[b] += ov;
                catns[size_t(b) * NCAT + cat] += ov;
            }
            ++count[b];
            if(dur > longest_dur[b])
            {
                longest_dur[b] = dur;
                longest[b]     = i;
            }
        }
    }
    for(int32_t b = 0; b < nb; ++b)
    {
        const double* c = &catns[size_t(b) * NCAT];
        topcat[b]       = uint8_t(std::max_element(c, c + NCAT) - c);
    }
    return scanned;
}
}
