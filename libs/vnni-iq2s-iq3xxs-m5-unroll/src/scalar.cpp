#include "codebooks.hpp"
#include "kernel.hpp"

#include <cmath>

namespace vnni_iq::detail {
namespace {

// Decode eight consecutive weights, including the odd integer scale.
// The power-of-two divisor and both block deltas are applied after the dot.
void decode(const iq2_s& w, unsigned i, int (&values)[8]) noexcept {
    const unsigned high = (w.qh[i / 4] >> (2 * (i % 4))) & 3;
    const auto grid = iq2s_grid[w.qs[i] + 256 * high];
    const int scale = 1 + 2 * ((w.scales[i / 4] >> (4 * ((i / 2) % 2))) & 15);
    for (unsigned j = 0; j < 8; ++j) {
        const int v = static_cast<int>((grid >> (8 * j)) & 255);
        values[j] = (w.qs[32 + i] & (1 << j) ? -v : v) * scale;
    }
}

void decode(const iq3_xxs& w, unsigned i, int (&values)[8]) noexcept {
    const auto bits = metadata(w, i / 4);
    const unsigned code = (bits >> (7 * (i % 4))) & 127;
    const unsigned signs = code | ((std::popcount(code) & 1u) << 7);
    const int scale = 1 + 2 * static_cast<int>(bits >> 28);
    for (unsigned j = 0; j < 8; ++j) {
        const auto grid = iq3xxs_grid[w.qs[2 * i + j / 4]];
        const int v = static_cast<int>((grid >> (8 * (j % 4))) & 255);
        values[j] = (signs & (1 << j) ? -v : v) * scale;
    }
}

template<std::size_t M, std::size_t R, class W>
void tile(problem<W> p, std::size_t row) noexcept {
    float totals[R][M]{};
    for (std::size_t b = 0; b < p.blocks; ++b) {
        std::int32_t sums[R][M]{};
        for (unsigned i = 0; i < 32; ++i) {
            int weights[R][8];
            for (std::size_t r = 0; r < R; ++r) {
                decode(p.weights[(row + r) * p.blocks + b], i, weights[r]);
            }
            columns<M>([&](auto m) {
                const auto* x = p.x[m * p.blocks + b].qs + 8 * i;
                for (unsigned j = 0; j < 8; ++j) {
                    for (std::size_t r = 0; r < R; ++r) sums[r][m] += weights[r][j] * x[j];
                }
            });
        }
        for (std::size_t r = 0; r < R; ++r) {
            const float d = from_half(p.weights[(row + r) * p.blocks + b].d) * scale_unit<W>;
            columns<M>([&](auto m) {
                totals[r][m] = std::fma(static_cast<float>(sums[r][m]),
                                        d * p.x[m * p.blocks + b].d, totals[r][m]);
            });
        }
    }
    for (std::size_t r = 0; r < R; ++r) {
        columns<M>([&](auto m) { p.out[m * p.rows + row + r] = totals[r][m]; });
    }
}

} // namespace

template<class W>
void scalar(problem<W> p, options opts) noexcept {
    run_tiles(p, opts, []<std::size_t M, std::size_t R>(problem<W> op, std::size_t row) {
        tile<M, R>(op, row);
    });
}

template void scalar(problem<iq2_s>, options) noexcept;
template void scalar(problem<iq3_xxs>, options) noexcept;

} // namespace vnni_iq::detail
