// Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
// Runtime test program (tests/README.md, "What the probe checks").
//
// Captures a graph of eight distinct scoped kernels on stream s1, then runs
// STEPS steps: a begin marker on s1, a graph replay on s1, two scoped eager
// kernels on stream s2 (ordered after the begin marker, and before the end
// marker), and an end marker on s1.
//
// It uses the ruppell C API if the tool is loaded (RUPPELL_TOOL_LIB), and runs
// unchanged without it, so the same program can be traced by rocprofv3 as the
// independent witness. Markers are launched either way, so the kernel
// sequence is identical under both tools.
//
// Hardware counters (gray-parrot): with RUPPELL_COUNTERS set, steps whose id mod N
// >= N - K (RUPPELL_COUNTER_STEPS=K/N, default 1/100; the Python API's rule) are
// counter steps: counting on before the begin marker once the device is idle, off after
// the end marker once the device has finished the step. RUPPELL_COUNTER_DRAIN chooses
// the drains as ruppell.workarounds does (1: both; stop; start; 0: neither): stopping with
// kernels still queued hung the GPU, and starting with kernels in flight hung a served
// model. GRAPH_PROBE_BUSY_US=N adds a one-thread kernel
// of N us per step on a third stream that nothing waits for, so kernels are in flight
// when the next step starts. GRAPH_PROBE_EAGER=N and GRAPH_PROBE_MEMSETS=N add N tiny eager
// kernels, or N memsets, per step, to size a counter step.
#include <hip/hip_runtime.h>

#include <dlfcn.h>

#include <cstdio>
#include <cstdlib>
#include <string>

#define HIP_CHECK(x)                                                                               \
    do                                                                                             \
    {                                                                                              \
        hipError_t e_ = (x);                                                                       \
        if(e_ != hipSuccess)                                                                       \
        {                                                                                          \
            std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_)); \
            std::exit(2);                                                                          \
        }                                                                                          \
    } while(0)

extern "C" int ruppell_marker_launch(void* stream, unsigned long long code);

namespace
{
using push_t   = int (*)(unsigned long long);
using pop_t    = int (*)();
using define_t = int (*)(unsigned long long, const char*, const char*, const char*);
using key_t_   = int (*)(unsigned long long);
using ctr_t    = int (*)(int, int, unsigned long long);
using fields_t = int (*)(unsigned long long, const char*);
push_t   r_push   = nullptr;
pop_t    r_pop    = nullptr;
define_t r_define = nullptr;
key_t_   r_key    = nullptr;
ctr_t    r_ctr    = nullptr;
fields_t r_fields = nullptr;

void
load_ruppell()
{
    const char* lib = std::getenv("RUPPELL_TOOL_LIB");
    if(!lib) return;
    void* h = dlopen(lib, RTLD_NOW | RTLD_NOLOAD);
    if(!h) h = dlopen(lib, RTLD_NOW);
    if(!h) return;
    auto active = reinterpret_cast<int (*)()>(dlsym(h, "ruppell_active"));
    if(!active || !active()) return;
    r_push   = reinterpret_cast<push_t>(dlsym(h, "ruppell_push"));
    r_pop    = reinterpret_cast<pop_t>(dlsym(h, "ruppell_pop"));
    r_define = reinterpret_cast<define_t>(dlsym(h, "ruppell_define"));
    r_key    = reinterpret_cast<key_t_>(dlsym(h, "ruppell_capture_key"));
    r_ctr    = reinterpret_cast<ctr_t>(dlsym(h, "ruppell_counters"));
    r_fields = reinterpret_cast<fields_t>(dlsym(h, "ruppell_step_fields"));
    std::printf("probe: ruppell API loaded\n");
}

void push(unsigned long long v) { if(r_push) r_push(v); }
void pop() { if(r_pop) r_pop(); }

constexpr unsigned long long MARKER = 1ull << 63;

void
marker(hipStream_t s, unsigned long long step, unsigned long long kind)
{
    push(MARKER | (step << 2) | kind);
    HIP_CHECK(static_cast<hipError_t>(ruppell_marker_launch(s, MARKER | (step << 2) | kind)));
    pop();
}

template <int K>
__global__ void
probe_kernel(float* x, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i < n) x[i] = x[i] * (1.0f + 0.001f * K) + float(K);
}

// Keeps the GPU busy for `ticks` of the wall clock (GRAPH_PROBE_BUSY_US), one thread.
__global__ void
busy_kernel(long long ticks)
{
    const long long t0 = wall_clock64();
    while(wall_clock64() - t0 < ticks)
    {
    }
}

using kfn = void (*)(float*, int);

// RUPPELL_COUNTER_DRAIN as ruppell.workarounds reads it (counter_drain_start, counter_drain_stop):
// unset, auto, 1, both or on: both; stop or start: that one; 0, none or off: neither. Unset, it
// follows RUPPELL_WORKAROUNDS=on|off when that is set.
void
counter_drains(bool& start, bool& stop)
{
    const char* dr  = std::getenv("RUPPELL_COUNTER_DRAIN");
    std::string v   = dr ? dr : "";
    const char* all = std::getenv("RUPPELL_WORKAROUNDS");
    if(v.empty() || v == "auto")
    {
        const std::string a = all ? all : "";
        start = stop = a != "off";
        return;
    }
    start = v == "1" || v == "both" || v == "on" || v == "start";
    stop  = v == "1" || v == "both" || v == "on" || v == "stop";
}
}  // namespace

int
main(int argc, char** argv)
{
    const int steps = argc > 1 ? std::atoi(argv[1]) : 1000;
    const int n     = 1 << 16;
    load_ruppell();
    // counter steps: K of every N (RUPPELL_COUNTER_STEPS), only with RUPPELL_COUNTERS set
    int ck = 0, cn = 1;
    if(r_ctr && std::getenv("RUPPELL_COUNTERS") && *std::getenv("RUPPELL_COUNTERS"))
    {
        ck = 1, cn = 100;
        if(const char* cs = std::getenv("RUPPELL_COUNTER_STEPS")) std::sscanf(cs, "%d/%d", &ck, &cn);
        if(cn < 1) cn = 1;
    }
    bool drain_start = true, drain_stop = true;
    counter_drains(drain_start, drain_stop);
    // GRAPH_PROBE_BUSY_US: each step also runs a one-thread kernel this long on a third stream that
    // nothing waits for, so it is still running when the next step starts (a
    // counter step starting with kernels in flight, as vLLM's decode does)
    const char* bu      = std::getenv("GRAPH_PROBE_BUSY_US");
    const long  busy_us = bu ? std::atol(bu) : 0;
    long long   busy_ticks = 0;
    if(busy_us > 0)
    {
        int khz = 0;
        HIP_CHECK(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, 0));
        busy_ticks = static_cast<long long>(busy_us) * khz / 1000;
    }
    // GRAPH_PROBE_EAGER=N: N more eager kernels per step on the graph's stream, so a counter step holds about
    // N + 14 dispatches (an eager training step's counter step, about 5,000, left the GPU
    // stuck at the next step; a served model's, about 600, did not)
    const char* ev    = std::getenv("GRAPH_PROBE_EAGER");
    const int   eager = ev ? std::atoi(ev) : 0;
    // GRAPH_PROBE_MEMSETS=N: N hipMemsetAsync per step on the graph's stream (that training step's counter step
    // also held 113 copies and 114 memsets)
    const char* mv      = std::getenv("GRAPH_PROBE_MEMSETS");
    const int   memsets = mv ? std::atoi(mv) : 0;
    // GRAPH_PROBE_EAGER_SYNC=N: wait for the graph's stream after every N of those eager kernels, so at most N are
    // queued at once; GRAPH_PROBE_STEP_SYNC=1: wait for the device at the end of every step (both: whether the
    // stall follows the kernels queued at once or the kernels a counter step holds; without ruppell, rocprofv3
    // --pmc counts every step, and the step sync stands in for the drains)
    const char* sv         = std::getenv("GRAPH_PROBE_EAGER_SYNC");
    const int   eager_sync = sv ? std::atoi(sv) : 0;
    const char* tv         = std::getenv("GRAPH_PROBE_STEP_SYNC");
    const bool  step_sync  = tv && std::atoi(tv) > 0;
    int counted = 0, refused = 0;
    if(r_define) r_define(11, "scope", "setup.init", "{\"op\":\"memset\"}");

    hipStream_t s1, s2;
    HIP_CHECK(hipStreamCreateWithFlags(&s1, hipStreamNonBlocking));
    HIP_CHECK(hipStreamCreateWithFlags(&s2, hipStreamNonBlocking));

    // step 0: setup, so every kernel of the program lands in a step with a scope
    float* x = nullptr;
    float* y = nullptr;
    HIP_CHECK(hipMalloc(&x, n * sizeof(float)));
    HIP_CHECK(hipMalloc(&y, n * sizeof(float)));
    marker(s1, 0, 1);
    push(11);
    HIP_CHECK(hipMemsetAsync(x, 0, n * sizeof(float), s1));
    HIP_CHECK(hipMemsetAsync(y, 0, n * sizeof(float), s1));
    pop();
    marker(s1, 0, 2);
    HIP_CHECK(hipStreamSynchronize(s1));
    hipEvent_t e_begin, e_side;
    HIP_CHECK(hipEventCreateWithFlags(&e_begin, hipEventDisableTiming));
    HIP_CHECK(hipEventCreateWithFlags(&e_side, hipEventDisableTiming));

    kfn graph_kernels[8] = {probe_kernel<0>, probe_kernel<1>, probe_kernel<2>, probe_kernel<3>,
                            probe_kernel<4>, probe_kernel<5>, probe_kernel<6>, probe_kernel<7>};
    const char* layer_names[8] = {"model.layers.0.attn", "model.layers.0.mlp.fc1",
                                  "model.layers.0.mlp.act", "model.layers.0.mlp.fc2",
                                  "model.layers.1.attn", "model.layers.1.mlp.fc1",
                                  "model.layers.1.mlp.act", "model.layers.1.mlp.fc2"};
    const char* ops[8] = {"attention", "linear", "gelu", "linear",
                          "attention", "linear", "gelu", "linear"};

    // scope ids 1..8 for graph kernels, 9..10 for eager side-stream kernels, 100 for the graph key
    if(r_define)
    {
        for(int k = 0; k < 8; ++k)
        {
            std::string attrs = std::string("{\"op\":\"") + ops[k] + "\",\"layer\":" +
                                std::to_string(k / 4) + ",\"shape\":[" + std::to_string(n) + "]}";
            r_define(k + 1, "scope", layer_names[k], attrs.c_str());
        }
        r_define(9, "scope", "side.update", "{\"op\":\"update\"}");
        r_define(10, "scope", "side.scale", "{\"op\":\"scale\"}");
        r_define(12, "scope", "side.busy", "{\"op\":\"busy\"}");
        r_define(13, "scope", "side.eager", "{\"op\":\"eager\"}");
        r_define(100, "graph", "decode.probe", "{\"batch\":1}");
    }
    hipStream_t s3 = nullptr;
    if(busy_ticks > 0) HIP_CHECK(hipStreamCreateWithFlags(&s3, hipStreamNonBlocking));

    // capture
    hipGraph_t     graph;
    hipGraphExec_t exec;
    if(r_key) r_key(100);
    HIP_CHECK(hipStreamBeginCapture(s1, hipStreamCaptureModeThreadLocal));
    for(int k = 0; k < 8; ++k)
    {
        push(k + 1);
        hipLaunchKernelGGL(graph_kernels[k], dim3(n / 256), dim3(256), 0, s1, x, n);
        pop();
    }
    HIP_CHECK(hipStreamEndCapture(s1, &graph));
    HIP_CHECK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    for(int step = 1; step <= steps; ++step)
    {
        const bool count = ck > 0 && (step % cn) >= cn - ck;
        if(count && drain_start) HIP_CHECK(hipDeviceSynchronize());
        const int group = count ? r_ctr(1, -1, step) : -1;
        if(count && group < 0) ++refused;
        if(r_fields)
        {
            // the step's fields, as the Python API writes them: a counter step names its group
            const std::string f = group >= 0 ? "{\"phase\": \"replay\", \"counters\": " + std::to_string(group) + "}"
                                             : std::string("{\"phase\": \"replay\"}");
            r_fields(step, f.c_str());
        }
        marker(s1, step, 1);
        HIP_CHECK(hipEventRecord(e_begin, s1));
        HIP_CHECK(hipGraphLaunch(exec, s1));
        HIP_CHECK(hipStreamWaitEvent(s2, e_begin, 0));
        push(9);
        hipLaunchKernelGGL(probe_kernel<8>, dim3(n / 256), dim3(256), 0, s2, y, n);
        pop();
        push(10);
        hipLaunchKernelGGL(probe_kernel<9>, dim3(n / 256), dim3(256), 0, s2, y, n);
        pop();
        HIP_CHECK(hipEventRecord(e_side, s2));
        HIP_CHECK(hipStreamWaitEvent(s1, e_side, 0));
        if(eager > 0)
        {
            push(13);
            for(int k = 0; k < eager; ++k)
            {
                hipLaunchKernelGGL(probe_kernel<10>, dim3(1), dim3(64), 0, s1, x, 64);
                if(eager_sync > 0 && (k + 1) % eager_sync == 0) HIP_CHECK(hipStreamSynchronize(s1));
            }
            pop();
        }
        if(memsets > 0)
        {
            push(13);
            for(int k = 0; k < memsets; ++k) HIP_CHECK(hipMemsetAsync(y, 0, 4096, s1));
            pop();
        }
        if(s3)
        {
            push(12);
            hipLaunchKernelGGL(busy_kernel, dim3(1), dim3(1), 0, s3, busy_ticks);
            pop();
        }
        marker(s1, step, 2);
        if(count)
        {
            if(drain_stop) HIP_CHECK(hipDeviceSynchronize());
            r_ctr(0, 0, 0);
            ++counted;
        }
        if(step_sync) HIP_CHECK(hipDeviceSynchronize());
    }
    HIP_CHECK(hipDeviceSynchronize());
    std::printf("probe: %d steps done (eager %d, eager sync %d, step sync %d)\n", steps, eager, eager_sync,
                step_sync ? 1 : 0);
    if(ck > 0)
        std::printf("probe: counter steps %d (%d/%d, drain start %d stop %d, busy %ld us, eager %d), refused %d\n", counted,
                    ck, cn, drain_start ? 1 : 0, drain_stop ? 1 : 0, busy_us, eager, refused);

    HIP_CHECK(hipGraphExecDestroy(exec));
    HIP_CHECK(hipGraphDestroy(graph));
    HIP_CHECK(hipFree(x));
    HIP_CHECK(hipFree(y));
    return 0;
}
