#pragma once

#include "dispatch.hpp"
#include "traits.hpp"

namespace iq::detail {

inline float half_to_float(std::uint16_t h) noexcept {
    const unsigned exponent = (h >> 10) & 31;
    const unsigned fraction = h & 1023;
    if (!exponent) {
        const float magnitude = float(fraction) * 0x1p-24f;
        return (h & 0x8000) ? -magnitude : magnitude;
    }
    const unsigned exp32 = exponent == 31 ? 255 : exponent + 112;
    return std::bit_cast<float>(std::uint32_t((h & 0x8000u) << 16 | exp32 << 23 | fraction << 13));
}

// One scale conversion per block and row. The integer dot product is exact
// until the common block scale is applied, independent of backend and tile.
template<class Traits, class Backend, unsigned M, unsigned Rows>
void tile(const typename Traits::Block* weights, const BlockQ8K* input, float* output,
          std::size_t blocks, std::size_t out_stride) noexcept {
    float result[Rows][M]{};
    for (std::size_t k = 0; k < blocks; ++k) {
        typename Backend::Sum sums[Rows][M]{};
        for (unsigned g = 0; g < 8; ++g) {
            const auto first = Backend::template unpack<Traits>(weights[k], g);
            typename Backend::Group second;
            if constexpr (Rows == 2) {
                second = Backend::template unpack<Traits>(weights[blocks + k], g);
            }
            for (unsigned m = 0; m < M; ++m) {
                const auto x = Backend::load(input[m * blocks + k].qs + g * 32);
                Backend::add(sums[0][m], first, x);
                if constexpr (Rows == 2) {
                    Backend::add(sums[1][m], second, x);
                }
            }
        }
        for (unsigned r = 0; r < Rows; ++r) {
            const float scale = half_to_float(weights[r * blocks + k].d) * Traits::normalization;
            for (unsigned m = 0; m < M; ++m) {
                const float d = scale * input[m * blocks + k].d;
                result[r][m] += float(Backend::reduce(sums[r][m])) * d;
            }
        }
    }
    for (unsigned r = 0; r < Rows; ++r) {
        for (unsigned m = 0; m < M; ++m) {
            output[m * out_stride + r] = result[r][m];
        }
    }
}

template<class Traits, class Backend, unsigned M>
void gemv_1row(const typename Traits::Block* weights, const BlockQ8K* input, float* output,
               std::size_t blocks, std::size_t rows) noexcept {
    tile<Traits, Backend, M, 1>(weights, input, output, blocks, rows);
}

template<class Traits, class Backend, unsigned M>
void gemv_2row(const typename Traits::Block* weights, const BlockQ8K* input, float* output,
               std::size_t blocks, std::size_t rows) noexcept {
    tile<Traits, Backend, M, 2>(weights, input, output, blocks, rows);
}

template<class Traits, class Backend, unsigned M>
void run_rows(const typename Traits::Block* weights, const BlockQ8K* input, float* output,
              std::size_t blocks, std::size_t rows, RowMode mode) noexcept {
    std::size_t r = 0;
    if (mode == RowMode::Two) {
        for (; r + 1 < rows; r += 2) {
            gemv_2row<Traits, Backend, M>(weights + r * blocks, input, output + r, blocks, rows);
        }
    }
    for (; r < rows; ++r) {
        gemv_1row<Traits, Backend, M>(weights + r * blocks, input, output + r, blocks, rows);
    }
}

template<class Backend>
void run(const MatrixView& matrix, const BlockQ8K* input, float* output,
         unsigned tokens, RowMode mode) noexcept {
    std::visit([&](auto weights) {
        using T = Traits<typename decltype(weights)::value_type>;
        const auto batch = [&]<unsigned M>() {
            run_rows<T, Backend, M>(weights.data(), input, output, matrix.cols / QK_K,
                                    matrix.rows, mode);
        };
        switch (tokens) {
            case 1: return batch.template operator()<1>();
            case 2: return batch.template operator()<2>();
            case 3: return batch.template operator()<3>();
            case 4: return batch.template operator()<4>();
            case 5: return batch.template operator()<5>();
            case 6: return batch.template operator()<6>();
            case 7: return batch.template operator()<7>();
            case 8: return batch.template operator()<8>();
        }
    }, matrix.blocks);
}

} // namespace iq::detail
