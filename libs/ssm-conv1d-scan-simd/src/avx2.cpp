// SPDX-License-Identifier: MIT
#include "conv.hpp"
#include "delta.hpp"
#include "kernels.hpp"

#include <immintrin.h>

namespace ssm_scan::detail {
namespace {

struct VectorConv {
    using Value = __m256;
    static constexpr std::size_t width = 8;
    static Value load(const float* p) noexcept { return _mm256_loadu_ps(p); }
    static void store(float* p, Value x) noexcept { _mm256_storeu_ps(p, x); }
    static Value madd(Value a, Value b, Value c) noexcept { return _mm256_fmadd_ps(a, b, c); }

    static Value silu(Value x) noexcept {
        // exp(-|x|) = 2^n exp(r), |r| <= log(2)/2. Keep the exponent
        // construction in normal range, including for saturated inputs.
        const Value a = _mm256_or_ps(x, _mm256_set1_ps(-0.0f));
        if (_mm256_movemask_ps(_mm256_cmp_ps(a, _mm256_set1_ps(-87.f), _CMP_LT_OQ))) {
            float lanes[width];
            store(lanes, x);
            for (float& lane : lanes) lane = ScalarConv::silu(lane);
            return load(lanes);
        }
        const Value n = _mm256_round_ps(_mm256_mul_ps(a, _mm256_set1_ps(1.442695041f)),
                                        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        Value r = madd(n, _mm256_set1_ps(-0.693359375f), a);
        r = madd(n, _mm256_set1_ps(0.00021219444f), r);
        const auto exponent = _mm256_add_epi32(_mm256_cvttps_epi32(n), _mm256_set1_epi32(127));
        const Value scale = _mm256_castsi256_ps(_mm256_slli_epi32(exponent, 23));
        // Degree-seven Taylor polynomial on the reduced interval.
        Value e = _mm256_set1_ps(1.f / 5040);
        e = madd(r, e, _mm256_set1_ps(1.f / 720));
        e = madd(r, e, _mm256_set1_ps(1.f / 120));
        e = madd(r, e, _mm256_set1_ps(1.f / 24));
        e = madd(r, e, _mm256_set1_ps(1.f / 6));
        e = madd(r, e, _mm256_set1_ps(0.5f));
        const Value one = _mm256_set1_ps(1.f);
        e = madd(r, e, one);
        e = _mm256_mul_ps(madd(r, e, one), scale);
        return _mm256_div_ps(_mm256_blendv_ps(x, _mm256_mul_ps(x, e), x),
                             _mm256_add_ps(one, e));
    }
};

float reduce(__m256 v) noexcept {
    const __m128 pairs = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    const __m128 halves = _mm_add_ps(pairs, _mm_movehl_ps(pairs, pairs));
    return _mm_cvtss_f32(_mm_add_ss(halves, _mm_shuffle_ps(halves, halves, 0x55)));
}

template<std::size_t S>
void recurrence_rows(const Recurrence& p, float* h, const float* x, float* y) noexcept {
    // Use independent accumulators to hide FMA dependency latency.
    constexpr std::size_t blocks = S == 16 ? 2 : 4;
    for (std::size_t d = 0; d < p.D.size(); ++d) {
        const auto input = _mm256_set1_ps(x[d]);
        __m256 sums[blocks]{};
        for (std::size_t r = 0; r < S; r += 8 * blocks) {
            for (std::size_t b = 0; b < blocks; ++b) {
                const auto i = r + 8 * b;
                const auto j = d * S + i;
                const auto drive = _mm256_mul_ps(input, _mm256_loadu_ps(p.B.data() + i));
                const auto next = _mm256_fmadd_ps(_mm256_loadu_ps(p.decay.data() + j),
                                                   _mm256_loadu_ps(h + j), drive);
                _mm256_storeu_ps(h + j, next);
                sums[b] = _mm256_fmadd_ps(next, _mm256_loadu_ps(p.C.data() + i), sums[b]);
            }
        }
        if constexpr (blocks == 4) {
            sums[0] = _mm256_add_ps(sums[0], sums[2]);
            sums[1] = _mm256_add_ps(sums[1], sums[3]);
        }
        y[d] = std::fma(p.D[d], x[d], reduce(_mm256_add_ps(sums[0], sums[1])));
    }
}

void recurrence(const Recurrence& p, float* h, const float* x, float* y) noexcept {
    switch (p.B.size()) {
        case 16: recurrence_rows<16>(p, h, x, y); break;
        case 64: recurrence_rows<64>(p, h, x, y); break;
        case 128: recurrence_rows<128>(p, h, x, y); break;
    }
}

__m256d load4(const float* p) noexcept {
    return _mm256_cvtps_pd(_mm_loadu_ps(p));
}

void store4(float* p, __m256d v) noexcept {
    _mm_storeu_ps(p, _mm256_cvtpd_ps(v));
}

// Tile over independent value columns. Recompute alpha*S on the second
// pass to avoid storing a rounded intermediate or allocating a scratch matrix.
template<std::size_t Blocks>
void delta_tile(const DeltaHead& h, float* state, float* out, std::size_t j) noexcept {
    const auto alpha = _mm256_set1_pd(h.alpha);
    __m256d residual[Blocks]{};
    for (std::size_t i = 0; i < h.dk; ++i) {
        const auto key = _mm256_set1_pd(h.k[i] * h.k_scale);
        const float* row = state + i * h.dv + j;
        for (std::size_t b = 0; b < Blocks; ++b) {
            const auto decayed = _mm256_mul_pd(alpha, load4(row + 4 * b));
            residual[b] = _mm256_fmadd_pd(key, decayed, residual[b]);
        }
    }
    const auto beta = _mm256_set1_pd(h.beta);
    for (std::size_t b = 0; b < Blocks; ++b)
        residual[b] = _mm256_mul_pd(beta, _mm256_sub_pd(load4(h.v + j + 4 * b), residual[b]));

    __m256d result[Blocks]{};
    for (std::size_t i = 0; i < h.dk; ++i) {
        const auto key = _mm256_set1_pd(h.k[i] * h.k_scale);
        const auto query = _mm256_set1_pd(h.q[i] * h.q_scale);
        float* row = state + i * h.dv + j;
        for (std::size_t b = 0; b < Blocks; ++b) {
            const auto decayed = _mm256_mul_pd(alpha, load4(row + 4 * b));
            const auto updated = _mm256_fmadd_pd(key, residual[b], decayed);
            result[b] = _mm256_fmadd_pd(query, updated, result[b]);
            store4(row + 4 * b, updated);
        }
    }
    for (std::size_t b = 0; b < Blocks; ++b) store4(out + j + 4 * b, result[b]);
}

void delta_head(const DeltaHead& h, float* state, float* out) noexcept {
    std::size_t j = 0;
    for (; j + 16 <= h.dv; j += 16) delta_tile<4>(h, state, out, j);
    for (; j + 4 <= h.dv; j += 4) delta_tile<1>(h, state, out, j);
    for (; j < h.dv; ++j) delta_column(h, state, out, j);
}

} // namespace

constinit const Kernels avx2{conv<VectorConv>, recurrence, delta<delta_head>};

} // namespace ssm_scan::detail
