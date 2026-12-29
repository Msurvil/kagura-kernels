#pragma once

#include "fixture.hpp"

#include <array>

namespace sample {
inline void header() {
    std::puts("M   fused_us  two_pass_us   fused_GB/s   two_pass_GB/s   speedup");
}

// Each timed sample returns microseconds per call. Alternate order to
// distribute drift and report medians for the same resident weights.
template<int N, class Measure>
void measure_pair(int m, Measure measure) {
    static_assert(N % 2 == 1);
    std::array<double, N> fused_us{}, two_pass_us{};
    for (int i = 0; i < N; ++i) {
        if (i % 2) two_pass_us[i] = measure(false);
        fused_us[i] = measure(true);
        if (!(i % 2)) two_pass_us[i] = measure(false);
    }
    std::sort(fused_us.begin(), fused_us.end());
    std::sort(two_pass_us.begin(), two_pass_us.end());
    const auto f = fused_us[N / 2], t = two_pass_us[N / 2];
    require(f > 0 && t > 0, "invalid timings");
    std::printf("%d %10.2f %12.2f %12.3f %15.3f %8.3fx\n",
                m, f, t, weight_bytes / (f * 1e3), weight_bytes / (t * 1e3), t / f);
}
} // namespace sample
