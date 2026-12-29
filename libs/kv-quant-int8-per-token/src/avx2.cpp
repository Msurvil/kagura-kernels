// SPDX-License-Identifier: MIT
#include "kernels.hpp"

#include <immintrin.h>

namespace kv_int8::detail {
namespace {

float reduce_sum(__m256 x) noexcept {
    __m128 halves = _mm_add_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1));
    halves = _mm_add_ps(halves, _mm_movehl_ps(halves, halves));
    return _mm_cvtss_f32(_mm_add_ss(halves, _mm_shuffle_ps(halves, halves, 1)));
}

template<class Row>
struct Avx2 {
    static constexpr auto D = Row::dim;

    static __m256i quant(const float* x, __m256 base, __m256 inv) noexcept {
        __m256 v = _mm256_loadu_ps(x);
        if constexpr (asymmetric<Row>) v = _mm256_sub_ps(v, base);
        return _mm256_cvtps_epi32(_mm256_mul_ps(v, inv));
    }

    static void pack(const float* x, Row& row) noexcept {
        __m256 lo = _mm256_loadu_ps(x), hi = lo;
        for (std::size_t i = 8; i < D; i += 8) {
            const auto v = _mm256_loadu_ps(x + i);
            lo = _mm256_min_ps(lo, v);
            hi = _mm256_max_ps(hi, v);
        }
        lo = _mm256_min_ps(lo, _mm256_permute2f128_ps(lo, lo, 1));
        hi = _mm256_max_ps(hi, _mm256_permute2f128_ps(hi, hi, 1));
        lo = _mm256_min_ps(lo, _mm256_permute_ps(lo, 0x4e));
        hi = _mm256_max_ps(hi, _mm256_permute_ps(hi, 0x4e));
        lo = _mm256_min_ps(lo, _mm256_permute_ps(lo, 0xb1));
        hi = _mm256_max_ps(hi, _mm256_permute_ps(hi, 0xb1));
        const float mul = prepare(_mm256_cvtss_f32(lo), _mm256_cvtss_f32(hi), x, row);
        if (mul == 0) return;
        const auto base = _mm256_set1_ps(offset(row)), inv = _mm256_set1_ps(mul);
        for (std::size_t i = 0; i < D; i += 32) {
            const auto ab = _mm256_packs_epi32(quant(x + i, base, inv), quant(x + i + 8, base, inv));
            const auto cd = _mm256_packs_epi32(quant(x + i + 16, base, inv), quant(x + i + 24, base, inv));
            __m256i bytes;
            if constexpr (asymmetric<Row>) bytes = _mm256_packus_epi16(ab, cd);
            else bytes = _mm256_packs_epi16(ab, cd);
            // Both narrowing instructions operate independently on 128-bit lanes.
            bytes = _mm256_permutevar8x32_epi32(bytes, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(row.data + i), bytes);
        }
    }

    static __m256 expand(const Row& row, std::size_t i) noexcept {
        const auto bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(row.data + i));
        if constexpr (asymmetric<Row>) return _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(bytes));
        return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bytes));
    }

    // Snapshot metadata before writing to out. Its floats can otherwise
    // alias the scale or offset, forcing broadcasts after every store.
    struct Decoder {
        const Row& row;
        __m256 scale, base;

        explicit Decoder(const Row& r) noexcept
            : row(r), scale(_mm256_set1_ps(r.scale)), base(_mm256_set1_ps(offset(r))) {}

        __m256 read(std::size_t i) const noexcept {
            if constexpr (asymmetric<Row>) return _mm256_fmadd_ps(expand(row, i), scale, base);
            return _mm256_mul_ps(expand(row, i), scale);
        }

        // Symmetric dots and accumulation can apply the scale once per row.
        __m256 operand(std::size_t i) const noexcept {
            if constexpr (asymmetric<Row>) return read(i);
            return expand(row, i);
        }
    };

    static void unpack(const Row& row, float* out) noexcept {
        const Decoder decoded(row);
        for (std::size_t i = 0; i < D; i += 8) _mm256_storeu_ps(out + i, decoded.read(i));
    }

    static __m256 partial(__m256 sum, const float* q, const Decoder& k, std::size_t i) noexcept {
        return _mm256_fmadd_ps(_mm256_loadu_ps(q + i), k.operand(i), sum);
    }

    static float dot(const float* q, const Row& k) noexcept {
        const Decoder decoded(k);
        __m256 a = _mm256_setzero_ps(), b = a, c = a, d = a;
        for (std::size_t i = 0; i < D; i += 32) {
            a = partial(a, q, decoded, i);
            b = partial(b, q, decoded, i + 8);
            c = partial(c, q, decoded, i + 16);
            d = partial(d, q, decoded, i + 24);
        }
        const float sum = reduce_sum(_mm256_add_ps(_mm256_add_ps(a, b), _mm256_add_ps(c, d)));
        if constexpr (asymmetric<Row>) return sum;
        return sum * k.scale;
    }

    static void accum(float* out, float w, const Row& v) noexcept {
        if constexpr (!asymmetric<Row>) w *= v.scale;
        const Decoder decoded(v);
        const auto weight = _mm256_set1_ps(w);
        for (std::size_t i = 0; i < D; i += 8) {
            const auto val = decoded.operand(i);
            _mm256_storeu_ps(out + i, _mm256_fmadd_ps(weight, val, _mm256_loadu_ps(out + i)));
        }
    }
};
} // namespace

constinit const Tables avx2_tables = make_tables<Avx2>(std::type_identity<Tables>{});

int avx2_dot(const std::int8_t* q, const std::int8_t* k, std::size_t d) noexcept {
    __m256i sum = _mm256_setzero_si256();
    for (std::size_t i = 0; i < d; i += 16) {
        const auto a = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(q + i)));
        const auto b = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(k + i)));
        sum = _mm256_add_epi32(sum, _mm256_madd_epi16(a, b));
    }
    // Every partial and final integer sum fits exactly into 24 bits.
    return static_cast<int>(reduce_sum(_mm256_cvtepi32_ps(sum)));
}
} // namespace kv_int8::detail
