// SPDX-License-Identifier: MIT
#include "kernels.hpp"

#include <array>
#include <bit>
#include <immintrin.h>
#include <utility>

namespace vbs::detail {
namespace {

unsigned vector_width(const std::uint32_t* src) noexcept {
    auto lanes = _mm256_setzero_si256();
    for (unsigned i = 0; i < 128; i += 8) {
        lanes = _mm256_or_si256(lanes, _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(src + i)));
    }
    auto four = _mm_or_si128(_mm256_castsi256_si128(lanes), _mm256_extracti128_si256(lanes, 1));
    four = _mm_or_si128(four, _mm_srli_si128(four, 8));
    four = _mm_or_si128(four, _mm_srli_si128(four, 4));
    return static_cast<unsigned>(std::bit_width(static_cast<unsigned>(_mm_cvtsi128_si32(four))));
}

// Specialize each row so splits at 32-bit boundaries are resolved at compile
// time. 'word' carries the unfinished group of eight 32-bit words between rows.
template<unsigned B, unsigned Row>
inline void pack_row(const std::uint32_t* src, std::uint8_t* dst, __m256i& word) noexcept {
    constexpr unsigned shift = Row * B % 32;
    constexpr unsigned group = Row * B / 32;
    const auto values = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + Row * 8));
    if constexpr (shift == 0) {
        word = values;
    } else {
        word = _mm256_or_si256(word, _mm256_slli_epi32(values, shift));
    }
    if constexpr (shift + B >= 32) {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + group * 32), word);
    }
    if constexpr (shift + B > 32) {
        word = _mm256_srli_epi32(values, 32 - shift);
    }
}

template<unsigned B, unsigned Group>
inline __m256i load_group(const std::uint8_t* src) noexcept {
    if constexpr (Group < B / 2) {
        return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + Group * 32));
    } else {
        static_assert(B % 2 && Group == B / 2);
        const auto tail = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + Group * 32));
        return _mm256_cvtepu16_epi32(tail);
    }
}

template<unsigned B, unsigned Row>
inline void unpack_row(const std::uint8_t* src, std::uint32_t* dst, __m256i& word) noexcept {
    constexpr unsigned shift = Row * B % 32;
    constexpr unsigned group = Row * B / 32;
    if constexpr (shift == 0) {
        word = load_group<B, group>(src);
    }
    auto values = _mm256_srli_epi32(word, shift);
    if constexpr (shift + B > 32) {
        word = load_group<B, group + 1>(src);
        values = _mm256_or_si256(values, _mm256_slli_epi32(word, 32 - shift));
    }
    const auto mask = _mm256_set1_epi32(static_cast<int>(UINT32_MAX >> (32 - B)));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + Row * 8), _mm256_and_si256(values, mask));
}

template<unsigned B>
void pack_block(const std::uint32_t* src, std::uint8_t* dst) noexcept {
    if constexpr (B != 0) {
        auto word = _mm256_setzero_si256();
        [&]<unsigned... Rows>(std::integer_sequence<unsigned, Rows...>) {
            (pack_row<B, Rows>(src, dst, word), ...);
        }(std::make_integer_sequence<unsigned, 16>{});
        if constexpr (B % 2) {
            // Each lane has exactly 16 unsigned bits left. Narrow without gaps.
            const auto tail = _mm_packus_epi32(_mm256_castsi256_si128(word),
                                               _mm256_extracti128_si256(word, 1));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + (B / 2) * 32), tail);
        }
    }
}

template<unsigned B>
void unpack_block(const std::uint8_t* src, std::uint32_t* dst) noexcept {
    auto word = _mm256_setzero_si256();
    if constexpr (B == 0) {
        for (unsigned i = 0; i < 128; i += 8) {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), word);
        }
    } else {
        [&]<unsigned... Rows>(std::integer_sequence<unsigned, Rows...>) {
            (unpack_row<B, Rows>(src, dst, word), ...);
        }(std::make_integer_sequence<unsigned, 16>{});
    }
}

constexpr auto packers = []<unsigned... B>(std::integer_sequence<unsigned, B...>) {
    return std::array{&pack_block<B>...};
}(std::make_integer_sequence<unsigned, 33>{});

constexpr auto unpackers = []<unsigned... B>(std::integer_sequence<unsigned, B...>) {
    return std::array{&unpack_block<B>...};
}(std::make_integer_sequence<unsigned, 33>{});

void vector_pack(const std::uint32_t* src, std::uint8_t* dst, unsigned width) noexcept {
    packers[width](src, dst);
}

void vector_unpack(const std::uint8_t* src, std::uint32_t* dst, unsigned width) noexcept {
    unpackers[width](src, dst);
}

} // namespace

const Kernels avx2{vector_width, vector_pack, vector_unpack};

} // namespace vbs::detail
