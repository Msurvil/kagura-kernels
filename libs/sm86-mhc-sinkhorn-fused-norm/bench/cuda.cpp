// SPDX-License-Identifier: MIT
#include "../support/gpu.hpp"

#include <array>
#include <iomanip>
#include <iostream>

namespace {
using sample::BF;
using sample::gpu::check;

struct Graph {
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    cudaEvent_t start{}, stop{};

    Graph() = default;
    Graph(const Graph&) = delete;
    Graph& operator=(const Graph&) = delete;
    ~Graph() {
        if (stop) cudaEventDestroy(stop);
        if (start) cudaEventDestroy(start);
        if (exec) cudaGraphExecDestroy(exec);
        if (graph) cudaGraphDestroy(graph);
    }
};

double measure(const sample::Data<BF>& d, const sample::gpu::Workspace& device,
               bool fused, std::vector<BF>& output) {
    const auto stream = device.stream.handle;
    Graph g;
    check(cudaStreamSynchronize(stream));
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    for (int i = 0; i < sample::layers; ++i) device.layer(d, fused, true);
    check(cudaStreamEndCapture(stream, &g.graph));
    std::size_t nodes = 0;
    check(cudaGraphGetNodes(g.graph, nullptr, &nodes));
    const std::size_t expected = sample::layers * (fused ? 2 : 5);
    sample::require(nodes == expected, "unexpected graph node count");
    check(cudaGraphInstantiateWithFlags(&g.exec, g.graph, 0));
    check(cudaEventCreate(&g.start));
    check(cudaEventCreate(&g.stop));

    std::array<double, 51> times{};
    for (int trial = -5; trial < int(times.size()); ++trial) {
        device.x.upload(d.x.data(), stream);
        check(cudaEventRecord(g.start, stream));
        check(cudaGraphLaunch(g.exec, stream));
        check(cudaEventRecord(g.stop, stream));
        check(cudaEventSynchronize(g.stop));
        float ms = 0;
        check(cudaEventElapsedTime(&ms, g.start, g.stop));
        if (trial >= 0) times[trial] = 1000.0 * ms;
    }
    device.x.download(output.data(), stream);
    check(cudaStreamSynchronize(stream));
    std::sort(times.begin(), times.end());
    const double median = times[times.size() / 2];
    std::cout << (fused ? "Fused " : "Split ") << nodes << " nodes  " << median
              << " us/round\n";
    return median;
}
}  // namespace

int main() try {
    if (!sample::gpu::select_device()) {
        std::cout << "No compatible CUDA device or driver\n";
        return 77;
    }
    const sample::Data<BF> d(sample::bench_config);
    const sample::gpu::Workspace device(d);
    auto split = d.x, fused = d.x;
    std::cout << std::fixed << std::setprecision(2)
              << "CUDA Graph BF16  layers=" << sample::layers << " M=" << d.config.m
              << " H=" << d.config.h << " iterations=" << d.config.sinkhorn_iters
              << "  median of 51 rounds\n";
    const double baseline = measure(d, device, false, split);
    const double optimized = measure(d, device, true, fused);
    const double error = sample::max_error(split, fused);
    sample::require(error < 1e-3, "40-layer CUDA output mismatch");
    std::cout << "Speedup " << baseline / optimized << "x  max_abs_err="
              << std::scientific << error << '\n';
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
