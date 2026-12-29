// SPDX-License-Identifier: MIT
#pragma once

#include <iq3s/iq3s.hpp>
#include <bit>
#include <cstring>

namespace iq3s::detail {
static_assert(std::endian::native == std::endian::little, "IQ3_S uses little-endian storage");

using Kernel = void (*)(MatrixView, const BlockQ8K*, std::size_t, float*) noexcept;
void scalar(MatrixView, const BlockQ8K*, std::size_t, float*) noexcept;
#ifdef IQ3S_X86
void avx2(MatrixView, const BlockQ8K*, std::size_t, float*) noexcept;
#endif
#ifdef IQ3S_VNNI
void vnni(MatrixView, const BlockQ8K*, std::size_t, float*) noexcept;
#endif

template<typename T>
inline T load(const void* address) noexcept {
    T result;
    std::memcpy(&result, address, sizeof(T));
    return result;
}

inline int multiplier(const BlockIQ3S& block, int group) noexcept {
    const int nibble = (block.scales[group / 2] >> ((group & 1) * 4)) & 15;
    return 1 + 2 * nibble;
}

inline void unpack_group(const BlockIQ3S& block, int group, std::int8_t* w) noexcept {
    for (int k = 0; k < 8; ++k) {
        const int j = group * 8 + k;
        const int index = block.qs[j] | (((block.qh[group] >> k) & 1) << 8);
        const auto word = iq3s_grid[static_cast<std::size_t>(index)];
        const int signs = block.signs[j / 2] >> ((j & 1) * 4);
        for (int c = 0; c < 4; ++c) {
            const int v = (word >> (8 * c)) & 255;
            w[4 * k + c] = static_cast<std::int8_t>((signs >> c) & 1 ? -v : v);
        }
    }
}
} // namespace iq3s::detail
