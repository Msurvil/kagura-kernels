#include "gpu.hpp"
#include "report.hpp"

namespace {

struct Event {
    cudaEvent_t handle{};
    Event() { sample::check(cudaEventCreate(&handle)); }
    ~Event() { cudaEventDestroy(handle); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
};

void benchmark(cudaStream_t stream, int m) {
    using namespace sample;
    Data host(m, layers);
    DeviceData gpu(host);
    cpu_chain(host.views(), false);
    const Graph baseline(stream, gpu.views, layers, false);
    const Graph fused_graph(stream, gpu.views, layers, true);
    for (const Graph* graph : {&baseline, &fused_graph}) {
        check(cudaMemsetAsync(gpu.views.odd.data(), 0xa5, gpu.views.odd.size_bytes(), stream));
        for (int i = 0; i < 10; ++i) graph->launch(stream);
        verify(stream, gpu.views.odd, host.odd);
    }

    Event start, stop;
    report<9>(m, [&](bool fuse) {
        const Graph& graph = fuse ? fused_graph : baseline;
        constexpr int repeats = 100;
        check(cudaEventRecord(start.handle, stream));
        for (int i = 0; i < repeats; ++i) graph.launch(stream);
        check(cudaEventRecord(stop.handle, stream));
        check(cudaEventSynchronize(stop.handle));
        float ms = 0;
        check(cudaEventElapsedTime(&ms, start.handle, stop.handle));
        verify(stream, gpu.views.odd, host.odd);
        return 1000.0 * ms / repeats;
    });
}

} // namespace

int main() {
    try {
        if (!sample::available()) return 77;
        sample::Stream stream;
        std::puts("CUDA Graph, median of 9 samples, 100 replays per sample, 120 vs 40 kernels");
        sample::header();
        for (int m = 1; m <= mhc::max_tokens; ++m) benchmark(stream.handle, m);
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
