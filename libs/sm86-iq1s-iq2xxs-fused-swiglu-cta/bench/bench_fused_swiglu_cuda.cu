// SPDX-License-Identifier: MIT
#include "gpu_fixture.cuh"

#include <charconv>
#include <string_view>

namespace fs = fused_swiglu;
namespace gpu = fs::gpu;
using fixtures::check;
using fixtures::Routing;

namespace {

struct Event {
    cudaEvent_t handle{};
    Event() { check(cudaEventCreate(&handle), "create timing event"); }
    ~Event() { cudaEventDestroy(handle); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
};

template<class Operation>
double measure(cudaStream_t stream, int iterations, Operation submit) {
    Event start, stop;
    check(submit(), "warm-up");
    check(cudaEventRecord(start.handle, stream), "start timing");
    for (int j = 0; j < iterations; ++j) check(submit(), "benchmark submission");
    check(cudaEventRecord(stop.handle, stream), "stop timing");
    check(cudaEventSynchronize(stop.handle), "wait for timing");
    float ms = 0;
    check(cudaEventElapsedTime(&ms, start.handle, stop.handle), "elapsed time");
    return double(ms) * 1000 / iterations;
}

int parse(std::string_view arg) {
    int value = 0;
    const auto end = arg.data() + arg.size();
    const auto result = std::from_chars(arg.data(), end, value);
    return result.ec == std::errc{} && result.ptr == end ? value : 0;
}

void compare(fs::Shape s, fixtures::DeviceData& device, Routing routing, int iterations) {
    const auto plan = device.plan(s, routing);
    const auto stream = device.stream.value;
    const auto* x = device.x.get();
    auto* y = device.y.get();
    auto* inter = device.inter.get();

    const auto parallel = measure(stream, iterations, [&] {
        return gpu::launch_unfused(plan, x, inter, y, stream);
    });
    const auto baseline = device.y.read(device.stream);
    const auto matched = measure(stream, iterations, [&] {
        return gpu::launch_unfused(plan, x, inter, y, stream, gpu::BaselineGrid::single_cta);
    });
    fixtures::parity(baseline, device.y.read(device.stream), s.h, "grid parity");
    const auto fused = measure(stream, iterations, [&] {
        return gpu::launch_fused(plan, x, y, stream);
    });
    fixtures::parity(baseline, device.y.read(device.stream), s.h, "fused parity");
    gpu::FusedSwigluGraphRunner graph;
    check(graph.capture(plan, x, y, stream), "graph capture");
    const auto replay = measure(stream, iterations, [&] { return graph.replay(stream); });
    fixtures::parity(baseline, device.y.read(device.stream), s.h, "graph parity");

    double payload = double(2 * s.io_size() * sizeof(float));
    for (int t = 0; t < s.m; ++t) {
        const auto bytes = plan.experts[t].format == fs::Format::iq2_xxs
                           ? sizeof(fs::BlockIQ2XXS) : sizeof(fs::BlockIQ1S);
        payload += double(3 * s.matrix_blocks() * bytes);
    }
    const auto saved = 2 * s.inter_size() * sizeof(float);
    const double two_bytes = payload + double(saved);
    std::printf("%s  inter traffic removed=%zu bytes\n", routing == Routing::core ? "IQ2_XXS" :
                routing == Routing::dynamic ? "IQ1_S" : "mixed", saved);
    const auto report = [](const char* name, double us, double bytes) {
        std::printf("  %-19s %10.3f us  %9.3f effective GB/s\n", name, us, bytes / (1000 * us));
    };
    report("unfused parallel", parallel, two_bytes);
    report("unfused single CTA", matched, two_bytes);
    report("fused single CTA", fused, payload);
    report("fused graph", replay, payload);
    std::printf("  fused speedup vs single CTA %.3fx, vs parallel %.3fx, "
                "effective bandwidth change vs single CTA %+.2f%%\n",
                matched / fused, parallel / fused, 100 * (payload * matched / (two_bytes * fused) - 1));
}
} // namespace

int main(int argc, char** argv) try {
    fs::Shape s;
    if (argc > 1) s.m = parse(argv[1]);
    const int iterations = argc > 2 ? parse(argv[2]) : 10;
    if (argc > 3 || !s.valid() || iterations <= 0) {
        std::fprintf(stderr, "usage: bench_fused_swiglu_cuda [M=1..8] [iterations>0]\n");
        return 2;
    }
    if (!fixtures::select_device()) return 77;
    std::printf("CUDA  H=%d I=%d M=%d iterations=%d\n", s.h, s.i, s.m, iterations);
    fixtures::Data data(s);
    fixtures::DeviceData device(s, data);
    compare(s, device, Routing::core, iterations);
    compare(s, device, Routing::dynamic, iterations);
    if (s.m > 1) compare(s, device, Routing::mixed, iterations);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
