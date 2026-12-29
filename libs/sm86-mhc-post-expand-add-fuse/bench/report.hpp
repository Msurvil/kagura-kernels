#pragma once

#include "data.hpp"

#include <algorithm>
#include <array>

namespace sample {

inline void header() {
    std::puts(" M   split_us   fused_us  speedup  split_GB/s  fused_GB/s   (40 layers)");
}

template<std::size_t Samples, class Measure>
void report(int m, Measure measure) {
    static_assert(Samples % 2 == 1);
    std::array<double, Samples> split_times{}, fused_times{};
    for (std::size_t i = 0; i < Samples; ++i) {
        // Alternate which path gets the first measurement.
        for (int j = 0; j < 2; ++j) {
            const bool fuse = (i + j) % 2 != 0;
            const double us = measure(fuse);
            if (us <= 0.0) throw std::runtime_error("invalid timer result");
            (fuse ? fused_times : split_times)[i] = us;
        }
    }
    std::sort(split_times.begin(), split_times.end());
    std::sort(fused_times.begin(), fused_times.end());
    const auto a = split_times[Samples / 2];
    const auto b = fused_times[Samples / 2];
    // Logical BF16 traffic. Coefficient reads and cache effects are excluded.
    const double kb = static_cast<double>(m) * hidden * layers * sizeof(bf16) / 1000.0;
    std::printf("%2d %10.2f %10.2f %7.3fx %11.2f %11.2f\n", m, a, b, a / b,
                20.0 * kb / a, 10.0 * kb / b);
}

} // namespace sample
