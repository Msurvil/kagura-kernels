#include "device.hpp"

#include <array>

namespace {

using test::check;
constexpr int repetitions = 100;
constexpr int samples = 7;

struct Timer {
    cudaEvent_t begin{}, end{};
    Timer() {
        check(cudaEventCreate(&begin), "create start event");
        check(cudaEventCreate(&end), "create stop event");
    }
    ~Timer() {
        check(cudaEventDestroy(begin), "destroy start event");
        check(cudaEventDestroy(end), "destroy stop event");
    }
    Timer(const Timer&) = delete;
    Timer& operator=(const Timer&) = delete;

    double measure(const mxqkv::Gemv& p, cudaStream_t stream, bool separate) const {
        const auto launch = separate ? mxqkv::launch_separate : mxqkv::launch_fused;
        check(cudaEventRecord(begin, stream), "start");
        for (int i = 0; i < repetitions; ++i) {
            check(launch(p, stream), "timed launch");
        }
        check(cudaEventRecord(end, stream), "stop");
        check(cudaEventSynchronize(end), "event sync");
        float ms = 0;
        check(cudaEventElapsedTime(&ms, begin, end), "elapsed time");
        test::require(ms > 0, "invalid event duration");
        return ms * 1000.0 / repetitions;
    }
};

} // namespace

int main() {
    if (!test::select_device()) {
        return 77;
    }
    test::Inputs inputs(mxqkv::max_m);
    inputs.randomize();
    const test::Device device(inputs);
    const Timer timer;
    std::printf("CUDA events, medians of %d batches of %d calls, 10 warm-ups\n",
                samples, repetitions);
    std::puts("M  fused us  3x us  fused GB/s  3x GB/s  speedup (3x/fused)");
    for (int m : {1, 4, 5, 8}) {
        const auto p = device.problem(m);
        for (int i = 0; i < 10; ++i) {
            check(mxqkv::launch_fused(p, device.stream), "fused warm-up");
            check(mxqkv::launch_separate(p, device.stream), "separate warm-up");
        }
        std::array<double, samples> fused{}, separate{};
        for (int i = 0; i < samples; ++i) {
            // Alternate the order to distribute clock and thermal drift.
            for (bool split : {i % 2 == 0, i % 2 != 0}) {
                (split ? separate : fused)[i] = timer.measure(p, device.stream, split);
            }
        }
        std::sort(fused.begin(), fused.end());
        std::sort(separate.begin(), separate.end());
        const double a = fused[samples / 2], b = separate[samples / 2];
        const double kb = test::logical_bytes(m) / 1e3;
        std::printf("%d %9.3f %8.3f %10.2f %9.2f %9.3fx\n", m, a, b, kb / a, kb / b, b / a);
    }
}
