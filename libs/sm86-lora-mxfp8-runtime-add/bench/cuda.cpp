#include "../support/cuda.hpp"

#include <algorithm>
#include <array>
#include <cstdio>

namespace {

using namespace sm86_lora;
using gpu::check;

constexpr int repetitions = 100;
constexpr int samples = 7;
using Timings = std::array<double, samples>;

double median(Timings t) {
    std::sort(t.begin(), t.end());
    return t[samples / 2];
}

double bandwidth(double us) {
    // Decimal effective bandwidth counts each base byte once per layer.
    return (weight_bytes + scale_bytes) / (us * 1000.0);
}

class Timer {
public:
    Timer() {
        check(cudaEventCreate(&start_));
        check(cudaEventCreate(&end_));
    }
    ~Timer() {
        cudaEventDestroy(start_);
        cudaEventDestroy(end_);
    }
    Timer(const Timer&) = delete;
    Timer& operator=(const Timer&) = delete;

    double measure(const gpu::Graph& graph, cudaStream_t stream) const {
        for (int i = 0; i < 5; ++i) graph.replay(stream);
        check(cudaEventRecord(start_, stream));
        for (int i = 0; i < repetitions; ++i) graph.replay(stream);
        check(cudaEventRecord(end_, stream));
        check(cudaEventSynchronize(end_));
        float ms = 0;
        check(cudaEventElapsedTime(&ms, start_, end_));
        gpu::require(ms > 0, "Empty timing interval");
        return ms * 1000.0 / repetitions;
    }

private:
    cudaEvent_t start_{}, end_{};
};

void benchmark(const gpu::Problem& d, int m, cudaStream_t stream) {
    const Timer timer;
    const auto layer = d.layer(m);
    check(set_adapter_async(d.state.data(), {}, stream));
    check(cudaStreamSynchronize(stream));
    const gpu::Graph bare(stream, 1, [&] {
        check(run_async(layer, nullptr, nullptr, stream));
    });
    const gpu::Graph dynamic(stream, 2, [&] {
        check(run_async(layer, d.state.data(), d.workspace.data(), stream));
    });
    // Rotate through all configurations each round, reusing the dynamic graph.
    Timings base{}, off{};
    std::array<Timings, sample::ranks.size()> enabled{};
    for (int i = 0; i < samples; ++i) {
        base[i] = timer.measure(bare, stream);
        check(set_adapter_async(d.state.data(), {}, stream));
        off[i] = timer.measure(dynamic, stream);
        for (std::size_t j = 0; j < enabled.size(); ++j) {
            const auto index = (i + j) % enabled.size();
            check(set_adapter_async(d.state.data(), d.adapter(sample::ranks[index]), stream));
            enabled[index][i] = timer.measure(dynamic, stream);
        }
    }
    const double raw = median(base);
    const double disabled = median(off);
    for (std::size_t i = 0; i < enabled.size(); ++i) {
        const double on = median(enabled[i]);
        std::printf("%2d %2d  %8.2f  %8.2f  %8.2f  %+9.2f  %+8.2f  %9.2f  %9.2f\n",
                    m, sample::ranks[i], raw, disabled, on, on - raw, on - disabled,
                    bandwidth(raw), bandwidth(on));
    }
}

} // namespace

int main() {
    if (!gpu::select_device()) return 77;
    check(check_local_memory());
    sample::Problem host;
    gpu::Problem device(host);
    gpu::Stream stream;
    std::printf("CUDA Graph median us/layer (%d x %d replays), effective base GB/s\n",
                samples, repetitions);
    std::puts(" M  r      bare       off        on    on-bare    on-off   bareGB/s     onGB/s");
    for (int m = 1; m <= max_batch; ++m)
        benchmark(device, m, stream.handle);
}
