#include "kernel.hpp"
#include "blocks.hpp"

#include <cmath>

namespace vnni_iq::detail {
namespace {

// Both encodings can be evaluated exactly in integer eighths of the block scale.
template<Format F>
float dot(const std::byte* row, std::span<const Q8K> x) noexcept {
    float sum = 0;
    for (const Q8K& a : x) {
        int total = 0;
        for (unsigned g = 0; g < 8; ++g) {
            const auto* q = a.qs + g * 32;
            int group = 0;
            if constexpr (F == Format::iq2_xxs) {
                const auto* p = row + 2 + g * 8;
                const unsigned meta = load32(p + 4);
                for (unsigned k = 0; k < 4; ++k) {
                    const auto mag = iq2_grid[std::to_integer<unsigned>(p[k])];
                    const auto signs = iq2_signs[(meta >> (7 * k)) & 127];
                    for (unsigned j = 0; j < 8; ++j)
                        group += q[k * 8 + j] * lane(mag, j) * lane(signs, j);
                }
                total += group * (2 * static_cast<int>(meta >> 28) + 1);
            } else {
                const unsigned meta = load16(row + 34 + g * 2);
                const int offset = meta & 0x8000 ? -1 : 1;
                for (unsigned k = 0; k < 4; ++k) {
                    const auto lo = std::to_integer<unsigned>(row[2 + g * 4 + k]);
                    const auto grid = iq1_grid[lo | (((meta >> (3 * k)) & 7) << 8)];
                    for (unsigned j = 0; j < 8; ++j)
                        group += q[k * 8 + j] * (8 * lane(grid, j) + offset);
                }
                total += group * (2 * static_cast<int>((meta >> 12) & 7) + 1);
            }
        }
        const float scale = (half(load16(row)) * 0.125f) * a.d;
        sum = std::fma(static_cast<float>(total), scale, sum);
        row += block_bytes(F);
    }
    return sum;
}

} // namespace

const Kernels scalar{dot<Format::iq2_xxs>, dot<Format::iq1_s>};

} // namespace vnni_iq::detail
