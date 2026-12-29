// SPDX-License-Identifier: MIT
#pragma once

#include <array>
#include <cstdint>

namespace checksum::detail {

// A linear map over GF(2) stored by columns. The same zero-byte operator
// advances a finalized CRC in combine() and a raw state in the SSE pipeline.
using Matrix = std::array<std::uint32_t, 32>;

constexpr std::uint32_t zero_byte(std::uint32_t r) noexcept {
    for (unsigned bit = 0; bit < 8; ++bit) {
        r = (r >> 1) ^ ((r & 1) ? 0x82f63b78u : 0u);
    }
    return r;
}

constexpr Matrix byte_matrix() noexcept {
    Matrix m{};
    for (unsigned i = 0; i < 32; ++i) {
        m[i] = zero_byte(1u << i);
    }
    return m;
}

constexpr std::uint32_t apply_matrix(const Matrix& m, std::uint32_t r) noexcept {
    std::uint32_t result = 0;
    for (unsigned i = 0; r; ++i, r >>= 1) {
        if (r & 1) {
            result ^= m[i];
        }
    }
    return result;
}

constexpr Matrix square(const Matrix& m) noexcept {
    Matrix result{};
    for (unsigned i = 0; i < 32; ++i) {
        result[i] = apply_matrix(m, m[i]);
    }
    return result;
}

} // namespace checksum::detail
