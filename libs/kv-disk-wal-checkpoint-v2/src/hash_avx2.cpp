#include "binary.hpp"

#include <immintrin.h>

namespace kvwal::detail {

void vector_rounds(std::uint64_t* lanes, const std::byte* data, std::size_t count) noexcept {
    auto state = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lanes));
    constexpr auto signed_bias = std::bit_cast<std::int64_t>(bias);
    const auto salt = _mm256_set1_epi64x(signed_bias);
    for (; count; --count, data += 32) {
        const auto input = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data));
        const auto x = _mm256_add_epi64(_mm256_xor_si256(input, state), salt);
        const auto product = _mm256_mul_epu32(x, _mm256_srli_epi64(x, 32));
        const auto rotated = _mm256_or_si256(_mm256_slli_epi64(x, 23), _mm256_srli_epi64(x, 41));
        state = _mm256_xor_si256(_mm256_add_epi64(rotated, product), _mm256_add_epi64(state, input));
    }
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(lanes), state);
}

} // namespace kvwal::detail
