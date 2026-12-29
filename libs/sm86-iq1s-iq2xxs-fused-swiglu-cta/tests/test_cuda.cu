// SPDX-License-Identifier: MIT
#include "gpu_fixture.cuh"

namespace fs = fused_swiglu;
namespace gpu = fs::gpu;
using fixtures::check;
using fixtures::parity;
using fixtures::Routing;

namespace {

void check_resources() {
    gpu::KernelResources info{};
    check(gpu::resources(info), "query kernel resources");
    for (const auto* kernel : {&info.fused, &info.w13, &info.w2}) {
        std::printf("registers=%d shared=%zu local=%zu\n", kernel->numRegs,
                    kernel->sharedSizeBytes, kernel->localSizeBytes);
        if (kernel->localSizeBytes || kernel->sharedSizeBytes > 48 * 1024) {
            throw std::runtime_error("kernel exceeds memory budget");
        }
    }
}

void verify(fs::Shape s, Routing routing) {
    fixtures::Data host(s);
    fixtures::DeviceData device(s, host);
    const auto cpu = host.plan(s, routing);
    const auto plan = device.plan(s, routing);
    const auto stream = device.stream.value;
    const auto* x = device.x.get();
    auto* y = device.y.get();
    std::vector<float> inter(s.inter_size()), ref(s.io_size());
    if (!fs::reference(cpu, host.x, inter, ref)) throw std::runtime_error("reference failed");

    check(gpu::launch_unfused(plan, x, device.inter.get(), y, stream), "parallel unfused");
    const auto two = device.y.read(device.stream);
    parity(inter, device.inter.read(device.stream), s.i, "global intermediate");
    parity(ref, two, s.h, "parallel vs reference");
    check(gpu::launch_unfused(plan, x, device.inter.get(), y, stream,
                               gpu::BaselineGrid::single_cta), "single CTA unfused");
    parity(two, device.y.read(device.stream), s.h, "baseline grid parity");

    check(cudaMemsetAsync(y, 0xff, s.io_size() * sizeof(float), stream), "poison output");
    check(gpu::launch_fused(plan, x, y, stream), "fused");
    const auto one = device.y.read(device.stream);
    parity(ref, one, s.h, "fused vs reference");
    parity(two, one, s.h, "fused vs unfused");

    gpu::FusedSwigluGraphRunner graph;
    if (graph.replay(stream) != cudaErrorInvalidResourceHandle) {
        throw std::runtime_error("replay before capture");
    }
    check(graph.capture(plan, x, y, stream), "capture");
    check(cudaMemsetAsync(y, 0xff, s.io_size() * sizeof(float), stream), "poison graph output");
    check(graph.replay(stream), "replay");
    if (device.y.read(device.stream) != one) throw std::runtime_error("graph mismatch");

    for (float& v : host.x) v *= -0.75f;
    device.x.upload(host.x, device.stream);
    check(graph.replay(stream), "replay changed inputs");
    if (!fs::reference(cpu, host.x, inter, ref)) throw std::runtime_error("reference failed");
    parity(ref, device.y.read(device.stream), s.h, "graph vs changed reference");
    std::printf("H=%d I=%d M=%d min cosine=%.9f\n", s.h, s.i, s.m,
                fixtures::min_cosine(one, two, s.h));
}
} // namespace

int main() try {
    if (!fixtures::select_device()) return 77;
    check_resources();
    verify({5120, 2304, 1}, Routing::core);
    verify({5120, 2304, 1}, Routing::dynamic);
    verify({512, 256, 4}, Routing::mixed);
    verify({256, 2560, 5}, Routing::mixed);
    verify({256, 512, 8}, Routing::mixed);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
