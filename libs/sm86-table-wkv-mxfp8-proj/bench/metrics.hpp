// SPDX-License-Identifier: MIT
#pragma once
#include <wkv/projection.hpp>

#include <algorithm>
#include <cstdio>
#include <vector>

namespace bench {

inline double median(std::vector<double>& values) {
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
}

inline void header() {
    std::puts("M   fused_us   split_us   speedup   fused_GB/s   split_GB/s");
}

// Effective bandwidth for the same useful payload on both paths. Exclude
// intermediate tensors and rereads, which depend on implementation and cache.
inline void report(int m, double fused_us, double split_us) {
    const double bytes = wkv::weight_count + wkv::scale_count +
                         sizeof(float) * m * (wkv::input_size + 3 * wkv::hidden_size);
    std::printf("%d %10.2f %10.2f %8.3fx %12.3f %12.3f\n",
                m, fused_us, split_us, split_us / fused_us,
                bytes / (fused_us * 1000.0), bytes / (split_us * 1000.0));
}

}  // namespace bench
