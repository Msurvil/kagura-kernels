#include "kernels.hpp"

#include <bit>
#include <cstring>
#include <immintrin.h>

namespace ragged::detail {
namespace {

template<class T>
void copy(const void* src, void* dst, std::size_t count, float) noexcept {
    const auto* in = static_cast<const T*>(src);
    auto* out = static_cast<T*>(dst);
    constexpr std::size_t step = 32 / sizeof(T);
    std::size_t i = 0;
    for (; count - i >= step; i += step) {
        const auto lanes = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in + i));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), lanes);
    }
    if (i != count) {
        std::memcpy(out + i, in + i, (count - i) * sizeof(T));
    }
}

inline __m256i splat(int value) noexcept {
    return _mm256_set1_epi32(value);
}

// Combine the two AVX2 halves in token order. All lanes are in [0, 65535].
inline __m128i narrow16(__m256i lanes) noexcept {
    return _mm_packus_epi32(_mm256_castsi256_si128(lanes), _mm256_extracti128_si256(lanes, 1));
}

inline __m256i encode_bf16(__m256i bits) noexcept {
    const auto upper = _mm256_srli_epi32(bits, 16);
    const auto lsb = _mm256_and_si256(upper, splat(1));
    const auto bias = _mm256_add_epi32(splat(0x7fff), lsb);
    const auto rounded = _mm256_srli_epi32(_mm256_add_epi32(bits, bias), 16);
    const auto mag = _mm256_and_si256(bits, splat(0x7fffffff));
    const auto nan = _mm256_cmpgt_epi32(mag, splat(0x7f800000));
    return _mm256_blendv_epi8(rounded, _mm256_or_si256(upper, splat(0x40)), nan);
}

inline __m256i encode_fp8(__m256 bits) noexcept {
    const auto raw = _mm256_castps_si256(bits);
    const auto sign = _mm256_and_si256(_mm256_srli_epi32(raw, 24), splat(0x80));
    const auto mag = _mm256_and_si256(raw, splat(0x7fffffff));
    const auto nan = _mm256_cmpgt_epi32(mag, splat(0x7f800000));
    const auto clamped = _mm256_min_epi32(mag, splat(std::bit_cast<int>(448.0f)));
    const auto lsb = _mm256_and_si256(_mm256_srli_epi32(clamped, 20), splat(1));
    const auto bias = _mm256_add_epi32(splat(0x7ffff), lsb);
    const auto top = _mm256_srli_epi32(_mm256_add_epi32(clamped, bias), 20);
    auto code = _mm256_sub_epi32(top, splat(120 << 3));

    const auto sub = _mm256_cmpgt_epi32(splat(121 << 23), mag);
    if (!_mm256_testz_si256(sub, sub)) {
        // Variable shifts >= 32 produce zero, including all FP32 subnormals.
        const auto shift = _mm256_sub_epi32(splat(141), _mm256_srli_epi32(mag, 23));
        const auto sig = _mm256_or_si256(_mm256_and_si256(mag, splat(0x7fffff)), splat(0x800000));
        const auto half = _mm256_sllv_epi32(splat(1), _mm256_sub_epi32(shift, splat(1)));
        const auto odd = _mm256_and_si256(_mm256_srlv_epi32(sig, shift), splat(1));
        const auto delta = _mm256_add_epi32(_mm256_sub_epi32(half, splat(1)), odd);
        const auto rounded = _mm256_srlv_epi32(_mm256_add_epi32(sig, delta), shift);
        code = _mm256_blendv_epi8(code, rounded, sub);
    }
    code = _mm256_blendv_epi8(code, splat(0x7f), nan);
    return _mm256_or_si256(sign, code);
}

inline __m256 decode_fp8(__m256i codes) noexcept {
    const auto mag = _mm256_and_si256(codes, splat(0x7f));
    const auto sign = _mm256_slli_epi32(_mm256_and_si256(codes, splat(0x80)), 24);
    auto bits = _mm256_add_epi32(_mm256_slli_epi32(mag, 20), splat(120 << 23));
    const auto sub = _mm256_cmpgt_epi32(splat(8), mag);
    const auto tiny = _mm256_mul_ps(_mm256_cvtepi32_ps(mag), _mm256_set1_ps(0x1p-9f));
    bits = _mm256_blendv_epi8(bits, _mm256_castps_si256(tiny), sub);
    const auto nan = _mm256_cmpeq_epi32(mag, splat(0x7f));
    bits = _mm256_blendv_epi8(bits, splat(0x7fc00000), nan);
    return _mm256_castsi256_ps(_mm256_or_si256(bits, sign));
}

template<class S, class D>
void convert(const void* src, void* dst, std::size_t count, float scale) noexcept {
    const auto* in = static_cast<const S*>(src);
    auto* out = static_cast<D*>(dst);
    const auto factor = _mm256_set1_ps(scale);
    std::size_t i = 0;
    for (; count - i >= 8; i += 8) {
        if constexpr (std::is_same_v<D, bf16>) {
            const auto bits = _mm256_castps_si256(_mm256_loadu_ps(in + i));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out + i), narrow16(encode_bf16(bits)));
        } else if constexpr (std::is_same_v<S, bf16>) {
            const auto words = _mm_loadu_si128(reinterpret_cast<const __m128i*>(in + i));
            const auto bits = _mm256_slli_epi32(_mm256_cvtepu16_epi32(words), 16);
            _mm256_storeu_ps(out + i, _mm256_castsi256_ps(bits));
        } else if constexpr (std::is_same_v<D, fp8_e4m3>) {
            const auto x = _mm256_div_ps(_mm256_loadu_ps(in + i), factor);
            const auto words = narrow16(encode_fp8(x));
            _mm_storel_epi64(reinterpret_cast<__m128i*>(out + i), _mm_packus_epi16(words, words));
        } else {
            const auto bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(in + i));
            const auto x = decode_fp8(_mm256_cvtepu8_epi32(bytes));
            _mm256_storeu_ps(out + i, _mm256_mul_ps(x, factor));
        }
    }
    if (i != count) {
        scalar_kernel(select_operation<S, D>())(in + i, out + i, count - i, scale);
    }
}

} // namespace

kernel avx2_kernel(operation op) noexcept {
    switch (op) {
    case operation::copy8:       return copy<fp8_e4m3>;
    case operation::copy16:      return copy<bf16>;
    case operation::copy32:      return copy<float>;
    case operation::encode_bf16: return convert<float, bf16>;
    case operation::decode_bf16: return convert<bf16, float>;
    case operation::encode_fp8:  return convert<float, fp8_e4m3>;
    case operation::decode_fp8:  return convert<fp8_e4m3, float>;
    }
    return nullptr;
}

} // namespace ragged::detail
