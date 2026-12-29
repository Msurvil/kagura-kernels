// SPDX-License-Identifier: MIT
#include "../tests/device.hpp"

namespace {
using namespace device;

struct Event {
    cudaEvent_t handle{};
    Event() { check(cudaEventCreate(&handle)); }
    ~Event() { cudaEventDestroy(handle); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
};

void measure(Workload& w, const Run& run, const Graph& graph, Mask mode) {
    w.set_mask(mode);
    run.update(w);
    graph.replay(run.stream);
    const auto reference = expected(w);
    require(run.read(w) == 0, "device fault");
    const float error = compare(w, reference);

    Event start;
    Event stop;
    for (int i = 0; i < 50; ++i) graph.replay(run.stream);
    constexpr int iterations = 200;
    std::array<float, 15> batches{};
    for (float& us : batches) {
        run.reset(w);
        check(cudaEventRecord(start.handle, run.stream));
        for (int i = 0; i < iterations; ++i) graph.replay(run.stream);
        check(cudaEventRecord(stop.handle, run.stream));
        check(cudaEventSynchronize(stop.handle));
        float ms = 0;
        check(cudaEventElapsedTime(&ms, start.handle, stop.handle));
        us = ms * (1000.0f / iterations);
    }
    std::sort(batches.begin(), batches.end());
    const float median = batches[batches.size() / 2];
    const unsigned active = mode == Mask::all ? 6 : mode == Mask::mixed ? 3 : 0;
    const bool target = w.tokens == 1 && w.rank <= 32 && mode == Mask::all;
    std::printf("M=%u r=%2u active=%u/6 median_us=%.3f max_abs_err=%.8g%s\n",
                w.tokens, w.rank, active, static_cast<double>(median), static_cast<double>(error),
                target ? (median < 15.0f ? " <15us met" : " <15us missed") : "");
}

}  // namespace

int main() try {
    if (!select_gpu()) {
        std::puts("No compatible CUDA device");
        return 77;
    }
    std::puts("CUDA Graph, FP16 A/B, FP32 accumulation, event timing per layer (15 x 200)");
    for (unsigned m : {1u, 8u}) {
        for (unsigned rank : {16u, 32u, 64u}) {
            Workload w(m, rank);
            Run run(w);
            Graph graph(run);
            for (auto mode : masks) measure(w, run, graph, mode);
        }
    }
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
