#include "internal.hpp"
#include "simd_integer.hpp"

namespace parity::detail {
namespace {
template<bool centered>
std::int32_t integer_dot(const std::int8_t* w, const std::uint8_t* x) noexcept {
    const auto a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w));
    const auto b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x));
    const auto zero = _mm256_setzero_si256();
    auto sums = _mm256_dpbusd_avx_epi32(zero, b, a);
    if constexpr (centered) {
        const auto bias = _mm256_dpbusd_avx_epi32(zero, _mm256_set1_epi8(-128), a);
        sums = _mm256_sub_epi32(sums, bias);
    }
    return horizontal_sum(sums);
}
} // namespace

std::int32_t vnni_raw(const std::int8_t* w, const std::uint8_t* x) noexcept {
    return integer_dot<false>(w, x);
}
float vnni_scaled(std::span<const WeightBlock> w, std::span<const ActivationBlock> x) noexcept {
    return scaled_dot<integer_dot<true>>(w, x);
}
} // namespace parity::detail
