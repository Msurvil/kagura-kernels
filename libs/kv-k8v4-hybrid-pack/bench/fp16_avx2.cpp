// SPDX-License-Identifier: MIT
#include "decode.hpp"
#include "fp16.hpp"

#include <immintrin.h>

namespace fp16 {
namespace {

void pack(const float* x, Block* dst, std::size_t n) noexcept {
    for (std::size_t i = 0; i < n; ++i, x += 32) {
        for (std::size_t j = 0; j < 32; j += 8) {
            const __m128i h = _mm256_cvtps_ph(_mm256_loadu_ps(x + j), _MM_FROUND_TO_NEAREST_INT);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst[i].data + j), h);
        }
    }
}

inline __m256 load8(const std::uint16_t* p) noexcept {
    return _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
}

float dot(const float* q, const Block* key, std::size_t n) noexcept {
    __m256 a = _mm256_setzero_ps(), b = a, c = a, d = a;
    for (std::size_t i = 0; i < n; ++i, q += 32) {
        const auto* src = key[i].data;
        a = _mm256_fmadd_ps(_mm256_loadu_ps(q), load8(src), a);
        b = _mm256_fmadd_ps(_mm256_loadu_ps(q + 8), load8(src + 8), b);
        c = _mm256_fmadd_ps(_mm256_loadu_ps(q + 16), load8(src + 16), c);
        d = _mm256_fmadd_ps(_mm256_loadu_ps(q + 24), load8(src + 24), d);
    }
    const __m256 v = _mm256_add_ps(_mm256_add_ps(a, b), _mm256_add_ps(c, d));
    __m128 r = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    return _mm_cvtss_f32(_mm_add_ss(r, _mm_shuffle_ps(r, r, 1)));
}

void accum(const Block* values, float weight, float* out, std::size_t n) noexcept {
    const __m256 w = _mm256_set1_ps(weight);
    for (std::size_t i = 0; i < n; ++i, out += 32) {
        for (std::size_t j = 0; j < 32; j += 8) {
            const __m256 x = load8(values[i].data + j);
            _mm256_storeu_ps(out + j, _mm256_fmadd_ps(w, x, _mm256_loadu_ps(out + j)));
        }
    }
}

}  // namespace

constinit const Ops f16c{"AVX2/FMA/F16C", pack, dot, accum, k8v4::detail::decode<dot, accum>};

}  // namespace fp16
