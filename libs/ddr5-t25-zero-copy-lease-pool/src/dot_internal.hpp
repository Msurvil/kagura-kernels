// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>

namespace t25::detail {

static inline std::int64_t dot_scalar(const std::uint8_t* a, const std::int8_t* w,
                               std::size_t n) noexcept {
    std::int64_t sum = 0;
    for (std::size_t i = 0; i < n; ++i) {
        sum += static_cast<int>(a[i]) * static_cast<int>(w[i]);
    }
    return sum;
}

std::int64_t dot_avx2(const std::uint8_t*, const std::int8_t*, std::size_t) noexcept;
std::int64_t dot_vnni(const std::uint8_t*, const std::int8_t*, std::size_t) noexcept;

} // namespace t25::detail
