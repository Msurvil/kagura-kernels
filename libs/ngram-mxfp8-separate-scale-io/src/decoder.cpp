#include "ngram/decoder.hpp"

#include <array>
#include <stdexcept>

namespace ngram {
namespace {

constexpr auto unscaled = [] {
    std::array<std::uint32_t, 256> bits{};
    for (std::size_t i = 0; i < bits.size(); ++i) {
        bits[i] = std::bit_cast<std::uint32_t>(decode_value(static_cast<Byte>(i), 127));
    }
    return bits;
}();

} // namespace

void decode_row(std::span<const Byte> codes, std::span<const Byte> scales,
                std::span<float> output) {
    if (codes.empty() || codes.size() % group_width != 0 ||
        scales.size() != codes.size() / group_width || output.size() != codes.size()) {
        throw std::invalid_argument("expected D codes, D/32 scales and D outputs");
    }
    for (std::size_t group = 0; group < scales.size(); ++group) {
        const auto base = group * group_width;
        const auto scale = scales[group];
        // The finite nonzero E4M3 exponents range from -9 to +8. When all
        // products stay normal, only the FP32 exponent field needs adjusting.
        if (scale >= 10 && scale <= 246) {
            const std::uint32_t adjustment = (std::uint32_t{scale} - 127u) << 23;
            for (std::size_t i = base; i < base + group_width; ++i) {
                const auto code = codes[i];
                const auto magnitude = code & 127u;
                auto bits = unscaled[code];
                if (magnitude != 0 && magnitude != 127) {
                    bits += adjustment;
                }
                output[i] = std::bit_cast<float>(bits);
            }
        } else {
            for (std::size_t i = base; i < base + group_width; ++i) {
                output[i] = decode_value(codes[i], scale);
            }
        }
    }
}

} // namespace ngram
