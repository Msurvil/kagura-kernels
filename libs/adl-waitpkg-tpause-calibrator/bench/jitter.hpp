#pragma once

#include <algorithm>
#include <cstdint>
#include <span>

namespace bench {

struct percentiles {
    std::uint64_t p50{}, p95{}, p99{};
};

// Nearest-rank percentiles. The benchmark accepts at most 1,000,000 samples.
inline percentiles summarize(std::span<std::uint64_t> errors) {
    if (errors.empty()) {
        return {};
    }
    std::sort(errors.begin(), errors.end());
    const auto at = [errors](std::size_t percent) {
        return errors[(percent * errors.size() - 1) / 100];
    };
    return {at(50), at(95), at(99)};
}

} // namespace bench
