#include "simd.hpp"

#include <cmath>
#include <cstring>
#include <immintrin.h>
#include <type_traits>

namespace prefill::detail {

void copy_avx2(const void* src, void* dst, std::size_t bytes) noexcept {
    const auto* from = static_cast<const std::byte*>(src);
    auto* to = static_cast<std::byte*>(dst);
    while (bytes >= 32) {
        const auto block = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(from));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(to), block);
        from += 32;
        to += 32;
        bytes -= 32;
    }
    if (bytes) {
        std::memcpy(to, from, bytes);
    }
}

template<class T>
static void accumulate(const T* src, float* dst, std::size_t width, float gate) noexcept {
    const auto weight = _mm256_set1_ps(gate);
    std::size_t i = 0;
    for (; i + 8 <= width; i += 8) {
        __m256 values;
        if constexpr (std::is_same_v<T, float>) {
            values = _mm256_loadu_ps(src + i);
        } else {
            const auto packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
            const auto extended = _mm256_cvtepu16_epi32(packed);
            values = _mm256_castsi256_ps(_mm256_slli_epi32(extended, 16));
        }
        const auto sum = _mm256_fmadd_ps(weight, values, _mm256_loadu_ps(dst + i));
        _mm256_storeu_ps(dst + i, sum);
    }
    for (; i < width; ++i) {
        if constexpr (std::is_same_v<T, float>) {
            dst[i] = std::fma(gate, src[i], dst[i]);
        } else {
            dst[i] = std::fma(gate, src[i].to_float(), dst[i]);
        }
    }
}

void add_avx2(const float* src, float* dst, std::size_t width, float gate) noexcept {
    accumulate(src, dst, width, gate);
}

void add_avx2(const BFloat16* src, float* dst, std::size_t width, float gate) noexcept {
    accumulate(src, dst, width, gate);
}

} // namespace prefill::detail
