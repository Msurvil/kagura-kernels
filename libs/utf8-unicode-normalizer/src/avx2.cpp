// SPDX-License-Identifier: MIT
#include "internal.hpp"

#include <immintrin.h>

namespace utf8::detail {
namespace {

inline std::uint32_t mask(__m256i v) noexcept {
    return static_cast<std::uint32_t>(_mm256_movemask_epi8(v));
}

// Condition on the lead immediately before each byte, even across 128-bit lanes.
// The continuation mask separately rejects any non-continuation in these positions.
inline std::uint32_t bad_second_bytes(__m256i last, __m256i v) noexcept {
    const auto bridge = _mm256_permute2x128_si256(last, v, 0x21);
    const auto prev = _mm256_alignr_epi8(v, bridge, 15);
    const auto e0 = _mm256_cmpeq_epi8(prev, _mm256_set1_epi8(-32));
    const auto ed = _mm256_cmpeq_epi8(prev, _mm256_set1_epi8(-19));
    const auto f0 = _mm256_cmpeq_epi8(prev, _mm256_set1_epi8(-16));
    const auto f4 = _mm256_cmpeq_epi8(prev, _mm256_set1_epi8(-12));
    const auto below_a0 = _mm256_cmpgt_epi8(_mm256_set1_epi8(-96), v);
    const auto below_90 = _mm256_cmpgt_epi8(_mm256_set1_epi8(-112), v);
    const auto bad3 = _mm256_or_si256(_mm256_and_si256(e0, below_a0),
                                      _mm256_andnot_si256(below_a0, ed));
    const auto bad4 = _mm256_or_si256(_mm256_and_si256(f0, below_90),
                                      _mm256_andnot_si256(below_90, f4));
    return mask(_mm256_or_si256(bad3, bad4));
}

} // namespace

ValidationResult validate_avx2(std::string_view text) noexcept {
    std::size_t pos = 0;
    std::uint32_t pending = 0;
    auto last = _mm256_setzero_si256();
    while (text.size() - pos >= 32) {
        const auto v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(text.data() + pos));
        const auto high = mask(v);
        if ((high | pending) != 0) {
            // Signed comparisons order high-bit bytes from 80 to FF. Exclude ASCII.
            const auto leads = high & mask(_mm256_cmpgt_epi8(v, _mm256_set1_epi8(-65))); // C0+
            const auto three = high & mask(_mm256_cmpgt_epi8(v, _mm256_set1_epi8(-33))); // E0+
            const auto four  = high & mask(_mm256_cmpgt_epi8(v, _mm256_set1_epi8(-17))); // F0+
            const auto illegal = (leads & mask(_mm256_cmpgt_epi8(_mm256_set1_epi8(-62), v)))
                               | (high & mask(_mm256_cmpgt_epi8(v, _mm256_set1_epi8(-12))));

            // Each lead requires 1, 2 or 3 following continuations. Bits 32..34
            // carry those obligations into the next block without a padded load.
            const auto required = pending | (std::uint64_t{leads} << 1)
                                 | (std::uint64_t{three} << 2) | (std::uint64_t{four} << 3);
            const auto mismatch = static_cast<std::uint32_t>(required) ^ (high ^ leads);
            if ((illegal | mismatch | bad_second_bytes(last, v)) != 0) break;
            pending = static_cast<std::uint32_t>(required >> 32);
        }
        last = v;
        pos += 32;
    }

    // Replay only the failing block or short tail, including any unfinished lead.
    // All preceding blocks passed, so pending implies a lead in the last three bytes.
    if (pending != 0) {
        do { --pos; } while ((byte(text[pos]) & 0xc0u) == 0x80u);
    }
    if (pos == text.size()) return {true, std::string_view::npos};
    auto result = validate_scalar(text.substr(pos));
    if (!result.valid) result.first_error_offset += pos;
    return result;
}

} // namespace utf8::detail
