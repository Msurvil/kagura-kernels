#include "fixture.hpp"

#include <array>
#include <chrono>

int main() {
    using clock = std::chrono::steady_clock;
    test::Inputs inputs(mxqkv::max_m);
    inputs.randomize();
    std::puts("FP32 host reference, median of 7 runs after 1 warm-up");
    std::puts("M      ms   logical GB/s    GFLOP/s       sample");
    for (const int m : {1, 4, 5, 8}) {
        test::Outputs outputs(m);
        const auto problem = inputs.problem(m, outputs);
        test::require(mxqkv::reference(problem), "CPU warm-up");
        std::array<double, 7> times{};
        for (auto& seconds : times) {
            const auto start = clock::now();
            const bool ok = mxqkv::reference(problem);
            seconds = std::chrono::duration<double>(clock::now() - start).count();
            test::require(ok, "CPU reference");
        }
        std::sort(times.begin(), times.end());
        const double seconds = times[times.size() / 2];
        std::printf("%d %8.3f %14.3f %10.3f %12.5f\n", m, seconds * 1e3,
                    test::logical_bytes(m) / seconds / 1e9,
                    2.0 * m * mxqkv::value_count / seconds / 1e9,
                    outputs.q.front() + outputs.key.back() + outputs.v.back());
    }
}
