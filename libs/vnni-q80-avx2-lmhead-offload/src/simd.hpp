// SPDX-License-Identifier: MIT
#pragma once

#include "internal.hpp"

#include <immintrin.h>

namespace lmhead::detail {

inline float sum_lanes(__m256 a) noexcept {
    const __m128 four = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
    const __m128 two = _mm_add_ps(four, _mm_movehl_ps(four, four));
    return _mm_cvtss_f32(_mm_add_ss(two, _mm_shuffle_ps(two, two, 0x55)));
}

inline __m256i codes(const Q8_0& block) noexcept {
    return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(block.codes));
}

// Specialize at the batch boundary, keeping the M accumulators in registers.
// Finish a vocabulary row before advancing to the next one.
template<class Row>
void project_rows(const Inputs& in, std::size_t begin, std::size_t end,
                  Partial* out, Row row) noexcept {
    auto project = [&]<std::size_t M>() {
        for (auto v = begin; v < end; ++v) {
            __m256 acc[M]{};
            row(in, v, acc);
            for (std::size_t m = 0; m < M; ++m) out[m].add(v, sum_lanes(acc[m]));
        }
    };
    switch (in.batch) {
    case 1: project.template operator()<1>(); break;
    case 2: project.template operator()<2>(); break;
    case 3: project.template operator()<3>(); break;
    case 4: project.template operator()<4>(); break;
    case 5: project.template operator()<5>(); break;
    case 6: project.template operator()<6>(); break;
    case 7: project.template operator()<7>(); break;
    case 8: project.template operator()<8>(); break;
    }
}

template<class Dot>
struct PackedRow {
    template<std::size_t M>
    void operator()(const Inputs& in, std::size_t v, __m256 (&acc)[M]) const noexcept {
        const auto* w = in.quantized + v * blocks_per_row;
        for (std::size_t b = 0; b < blocks_per_row; ++b) {
            const Dot dot(codes(w[b]));
            const float scale = decode_scale(w[b].scale);
            for (std::size_t m = 0; m < M; ++m) {
                const auto& x = in.packed_states[m * blocks_per_row + b];
                const auto d = _mm256_cvtepi32_ps(dot(codes(x)));
                const auto s = _mm256_set1_ps(scale * in.state_scales[m * blocks_per_row + b]);
                acc[m] = _mm256_fmadd_ps(d, s, acc[m]);
            }
        }
    }
};
} // namespace lmhead::detail
