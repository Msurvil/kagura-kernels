// SPDX-License-Identifier: MIT
#include "internal.hpp"

#ifdef JSON_ARENA_X86
#include <immintrin.h>

namespace json_arena::detail {

// Keep the ISA-specific code isolated from the baseline dispatch and scalar code.
#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2")))
#endif
Block scan32(const char* data) noexcept {
    const auto bytes = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data));
    const auto quotes = _mm256_cmpeq_epi8(bytes, _mm256_set1_epi8('"'));
    const auto slash = _mm256_cmpeq_epi8(bytes, _mm256_set1_epi8('\\'));
    // Signed comparison also catches all UTF-8 bytes with their top bit set.
    const auto controls = _mm256_cmpgt_epi8(_mm256_set1_epi8(' '), bytes);
    const auto special = _mm256_or_si256(controls, _mm256_or_si256(quotes, slash));

    const auto folded = _mm256_or_si256(bytes, _mm256_set1_epi8(0x20));
    const auto brackets = _mm256_or_si256(
        _mm256_cmpeq_epi8(folded, _mm256_set1_epi8('{')),
        _mm256_cmpeq_epi8(folded, _mm256_set1_epi8('}')));
    const auto separators = _mm256_or_si256(
        _mm256_cmpeq_epi8(bytes, _mm256_set1_epi8(':')),
        _mm256_cmpeq_epi8(bytes, _mm256_set1_epi8(',')));
    const auto punctuation = _mm256_or_si256(quotes, _mm256_or_si256(brackets, separators));

    const auto spaces = _mm256_or_si256(
        _mm256_or_si256(_mm256_cmpeq_epi8(bytes, _mm256_set1_epi8(' ')),
                        _mm256_cmpeq_epi8(bytes, _mm256_set1_epi8('\t'))),
        _mm256_or_si256(_mm256_cmpeq_epi8(bytes, _mm256_set1_epi8('\r')),
                        _mm256_cmpeq_epi8(bytes, _mm256_set1_epi8('\n'))));
    return {static_cast<std::uint32_t>(_mm256_movemask_epi8(spaces)),
            static_cast<std::uint32_t>(_mm256_movemask_epi8(punctuation)),
            static_cast<std::uint32_t>(_mm256_movemask_epi8(special))};
}

} // namespace json_arena::detail
#endif
