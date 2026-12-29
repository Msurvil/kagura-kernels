#pragma once

#include <cstddef>
#include <limits>

namespace mxfp8 {

inline constexpr int block_size = 32;

struct Shape {
    int m;
    int n;
    int k;

    [[nodiscard]] constexpr bool valid() const noexcept {
        if ((m != 1 && m != 2 && m != 4 && m != 5 && m != 8) ||
            n <= 0 || k <= 0 || k % block_size != 0) {
            return false;
        }
        constexpr auto limit = (std::numeric_limits<std::size_t>::max)();
        return limit / n >= static_cast<std::size_t>(k) &&
               limit / (sizeof(float) * m) >= static_cast<std::size_t>(n > k ? n : k);
    }
};

} // namespace mxfp8
