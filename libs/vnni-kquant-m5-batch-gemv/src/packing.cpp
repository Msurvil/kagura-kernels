#include <kquant/kquant.hpp>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace kquant {

template<Weight W>
bool pack_codes(W& dst, std::span<const std::uint8_t, 256> codes) noexcept {
    constexpr unsigned limit = std::same_as<W, SB4> ? 16 : std::same_as<W, SB5> ? 32 : 64;
    for (auto c : codes)
        if (c >= limit) return false;
    std::fill_n(dst.low, 128, std::uint8_t{0});
    if constexpr (!std::same_as<W, SB4>) std::fill_n(dst.high, sizeof(dst.high), std::uint8_t{0});
    for (unsigned stripe = 0; stripe < 8; ++stripe) {
        for (unsigned lane = 0; lane < 32; ++lane) {
            const unsigned c = codes[(lane / 4) * 32 + stripe * 4 + lane % 4];
            dst.low[32 * (stripe / 2) + lane] |= std::uint8_t((c & 15u) << (4 * (stripe % 2)));
            if constexpr (std::same_as<W, SB5>)
                dst.high[lane] |= std::uint8_t((c >> 4) << stripe);
            if constexpr (std::same_as<W, SB6>)
                dst.high[32 * (stripe / 4) + lane] |= std::uint8_t((c >> 4) << (2 * (stripe % 4)));
        }
    }
    return true;
}

template bool pack_codes(SB4&, std::span<const std::uint8_t, 256>) noexcept;
template bool pack_codes(SB5&, std::span<const std::uint8_t, 256>) noexcept;
template bool pack_codes(SB6&, std::span<const std::uint8_t, 256>) noexcept;

Q8_1 quantize(std::span<const float, 32> values) {
    float peak = 0;
    for (float v : values) {
        if (!std::isfinite(v)) throw std::invalid_argument("Nonfinite activation");
        peak = std::max(peak, std::abs(v));
    }
    Q8_1 q{};
    if (peak == 0) return q;
    q.scale = std::max(peak / 127.0f, std::numeric_limits<float>::denorm_min());
    for (std::size_t j = 0; j < 32; ++j) {
        q.qs[j] = static_cast<std::int8_t>(std::clamp(std::round(values[j] / q.scale), -127.f, 127.f));
        q.sum_q += q.qs[j];
    }
    return q;
}

} // namespace kquant
