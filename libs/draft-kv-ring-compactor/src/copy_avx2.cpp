#include "copy.hpp"

#ifdef DRAFT_KV_HAS_AVX2
#include <cstring>
#include <immintrin.h>

namespace draft_kv::detail {

void copy_avx2(std::byte* destination, const std::byte* source, std::size_t bytes) noexcept {
    while (bytes >= 128) {
        const auto a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(source));
        const auto b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(source + 32));
        const auto c = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(source + 64));
        const auto d = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(source + 96));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(destination), a);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(destination + 32), b);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(destination + 64), c);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(destination + 96), d);
        destination += 128;
        source += 128;
        bytes -= 128;
    }
    while (bytes >= 32) {
        const auto x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(source));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(destination), x);
        destination += 32;
        source += 32;
        bytes -= 32;
    }
    if (bytes != 0) {
        std::memcpy(destination, source, bytes);
    }
}

} // namespace draft_kv::detail
#endif
