// SPDX-License-Identifier: MIT
#pragma once

#include <avx_iq2s_moe/iq2s.hpp>

#include <cstring>

namespace iq2s::detail {

using Kernel = void (*)(const MatrixView&, std::size_t, const BlockQ8K*, float*) noexcept;
void scalar(const MatrixView&, std::size_t, const BlockQ8K*, float*) noexcept;
void avx2(const MatrixView&, std::size_t, const BlockQ8K*, float*) noexcept;
void avx_vnni(const MatrixView&, std::size_t, const BlockQ8K*, float*) noexcept;
Kernel resolve(Backend backend) noexcept;

inline BlockIQ2S load_block(const std::byte* data) noexcept {
    BlockIQ2S block;
    std::memcpy(&block, data, sizeof(block));
    return block;
}

inline std::uint64_t magnitudes(const BlockIQ2S& b, unsigned group) noexcept {
    const unsigned hi = (b.qh[group / 4] >> (2 * (group % 4))) & 3;
    return iq2s_grid[b.qs[group] + 256 * hi];
}

inline int scale_code(const BlockIQ2S& b, unsigned pair) noexcept {
    return (b.scales[pair / 2] >> (4 * (pair % 2))) & 15;
}

inline int weight(std::uint64_t word, unsigned signs, unsigned j) noexcept {
    const int mag = static_cast<int>((word >> (8 * j)) & 255);
    return ((signs >> j) & 1) ? -mag : mag;
}

} // namespace iq2s::detail
