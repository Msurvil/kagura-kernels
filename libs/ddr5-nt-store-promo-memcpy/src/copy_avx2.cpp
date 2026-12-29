#include "copy_avx2.hpp"

#include <ddr5/promo_memcpy.hpp>

#include <cstdint>
#include <cstring>
#include <immintrin.h>

namespace ddr5::detail {
namespace {

constexpr std::size_t line = preferred_alignment;
constexpr std::size_t width = sizeof(__m256i);
static_assert(line == 2 * width);

inline __m256i load(const std::byte* src) noexcept {
    return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src));
}

template<bool Stream>
inline void copy_line(std::byte* dst, const std::byte* src) noexcept {
    const auto low = load(src);
    const auto high = load(src + width);
    if constexpr (Stream) {
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst), low);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + width), high);
    } else {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), low);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + width), high);
    }
}

// Use the same load pattern and unrolling for both store policies.
template<bool Stream>
void copy_lines(std::byte* dst, const std::byte* src, std::size_t bytes) noexcept {
    while (bytes >= 4 * line) {
        copy_line<Stream>(dst, src);
        copy_line<Stream>(dst + line, src + line);
        copy_line<Stream>(dst + 2 * line, src + 2 * line);
        copy_line<Stream>(dst + 3 * line, src + 3 * line);
        dst += 4 * line;
        src += 4 * line;
        bytes -= 4 * line;
    }
    while (bytes >= line) {
        copy_line<Stream>(dst, src);
        dst += line;
        src += line;
        bytes -= line;
    }
    if constexpr (Stream) {
        _mm_sfence();
    } else if (bytes >= width) {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), load(src));
        dst += width;
        src += width;
        bytes -= width;
    }
    if (bytes != 0) {
        std::memcpy(dst, src, bytes);
    }
}

} // namespace

void stream_avx2(std::byte* dst, const std::byte* src, std::size_t bytes) noexcept {
    const auto offset = reinterpret_cast<std::uintptr_t>(dst) & (line - 1);
    if (offset != 0) {
        // Never mix streaming and temporal writes within a destination line.
        const auto head = line - offset;
        if (bytes < head + line) {
            std::memcpy(dst, src, bytes);
            return;
        }
        std::memcpy(dst, src, head);
        dst += head;
        src += head;
        bytes -= head;
    }
    copy_lines<true>(dst, src, bytes);
}

void regular_avx2(std::byte* dst, const std::byte* src, std::size_t bytes) noexcept {
    copy_lines<false>(dst, src, bytes);
}

} // namespace ddr5::detail
