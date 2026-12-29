#include <mla/pack.hpp>
#include "detail.hpp"

#include <algorithm>

namespace mla {
namespace {

float peak(const float* data, int size) noexcept {
    // IEEE binary32 magnitudes have the same order as unsigned integers.
    unsigned result = 0;
    for (int i = 0; i < size; ++i) {
        const auto magnitude = detail::bits(detail::finite_or_zero(data[i])) & 0x7fffffffu;
        result = std::max(result, magnitude);
    }
    return detail::from_bits(result);
}

template<int Exponent, int Mantissa>
constexpr float decode(unsigned code) noexcept {
    constexpr unsigned bias = (1u << (Exponent - 1)) - 1;
    constexpr unsigned sign_bit = 1u << (Exponent + Mantissa);
    const unsigned magnitude = code & (sign_bit - 1);
    const unsigned exponent = magnitude >> Mantissa;
    const unsigned mantissa = magnitude & ((1u << Mantissa) - 1);
    const float value = exponent == 0
        ? static_cast<float>(mantissa) * detail::from_bits((128u - bias - Mantissa) << 23)
        : detail::from_bits(((exponent + 127u - bias) << 23) | (mantissa << (23 - Mantissa)));
    return (code & sign_bit) ? -value : value;
}

float rescale(float x, float scale) noexcept {
    // The rounded scale times the largest code can slightly exceed FLT_MAX.
    constexpr double limit = std::numeric_limits<float>::max();
    return static_cast<float>(std::clamp(static_cast<double>(x) * scale, -limit, limit));
}

} // namespace

void pack_row(const Row& input, Slot& output) noexcept {
    for (int block = 0; block < blocks; ++block) {
        const int c = block * latent_block;
        const int k = block * rope_block;
        const float cs = detail::scale(peak(input.c_kv + c, latent_block), 448.0f);
        const float ks = detail::scale(peak(input.k_pe + k, rope_block), 6.0f);
        output.c_scale[block] = cs;
        output.k_scale[block] = ks;
        for (int i = c; i < c + latent_block; ++i) {
            output.c_kv[i] = detail::fp8(detail::finite_or_zero(input.c_kv[i]) / cs);
        }
        for (int i = k; i < k + rope_block; i += 2) {
            const auto low = detail::fp4(detail::finite_or_zero(input.k_pe[i]) / ks);
            const auto high = detail::fp4(detail::finite_or_zero(input.k_pe[i + 1]) / ks);
            output.k_pe[i / 2] = static_cast<std::uint8_t>(low | (high << 4));
        }
    }
}

void unpack(const Slot& input, Row& output) noexcept {
    for (int i = 0; i < latent_size; ++i) {
        const auto code = input.c_kv[i];
        output.c_kv[i] = (code & 127) == 127
            ? std::numeric_limits<float>::quiet_NaN()
            : rescale(decode<4, 3>(code), input.c_scale[i / latent_block]);
    }
    for (int i = 0; i < rope_size; ++i) {
        const auto code = (input.k_pe[i / 2] >> (4 * (i & 1))) & 15;
        output.k_pe[i] = rescale(decode<2, 1>(code), input.k_scale[i / rope_block]);
    }
}

bool pack(std::span<const Row> rows, std::span<Slot> ring, std::uint32_t& next) noexcept {
    if (rows.empty() || rows.size() > max_rows || ring.empty() ||
        ring.size() > std::numeric_limits<std::uint32_t>::max()) return false;

    const auto capacity = static_cast<std::uint32_t>(ring.size());
    const auto count = static_cast<std::uint32_t>(rows.size());
    const auto base = next < capacity ? next : next % capacity;
    for (auto i = count - std::min(count, capacity); i < count; ++i) {
        pack_row(rows[i], ring[detail::advance(base, i, capacity)]);
    }
    next = detail::advance(base, count, capacity);
    return true;
}

} // namespace mla
