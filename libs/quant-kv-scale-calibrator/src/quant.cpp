#include "detail.hpp"

namespace kvcal {
namespace {

void validate(Spec s) {
    detail::require(s.heads && s.channels && s.group_size && s.group_size <= s.channels,
                    "invalid KV dimensions or group size");
    detail::require(s.format >= Format::i8_symmetric && s.format <= Format::e4m3, "unknown KV format");
}

std::size_t row_bytes(Spec s) {
    return detail::packed(s.format) ? s.channels / 2 + s.channels % 2 : s.channels;
}

} // namespace

std::size_t Spec::elements_per_token() const {
    validate(*this);
    return detail::product(heads, channels);
}

std::size_t Spec::groups_per_head() const {
    validate(*this);
    return 1 + (channels - 1) / group_size;
}

std::size_t Spec::scales_per_token() const {
    return detail::product(heads, groups_per_head());
}

std::size_t Spec::bytes_per_token() const {
    validate(*this);
    return detail::product(heads, row_bytes(*this));
}

std::uint8_t encode_e4m3(float value) noexcept {
    const auto bits = std::bit_cast<std::uint32_t>(value);
    const auto sign = (bits >> 24) & 0x80u;
    const auto magnitude = bits & 0x7fffffffu;
    if (magnitude > 0x7f800000u) return static_cast<std::uint8_t>(sign | 0x7fu);
    if (magnitude >= std::bit_cast<std::uint32_t>(448.0f))
        return static_cast<std::uint8_t>(sign | 0x7eu);

    // Align the binary32 significand to the E4M3 grid and round ties to even.
    const auto exponent = magnitude >> 23;
    if (exponent < 117) return static_cast<std::uint8_t>(sign); // below 2^-10
    const auto shift = 20u + (exponent < 121 ? 121u - exponent : 0u);
    const auto significand = (magnitude & 0x7fffffu) | 0x800000u;
    const auto halfway = 1u << (shift - 1);
    const auto rounded = (significand + halfway - 1u + ((significand >> shift) & 1u)) >> shift;
    const auto base = exponent > 121 ? (exponent - 121) * 8u : 0u;
    return static_cast<std::uint8_t>(sign | (base + rounded));
}

float decode_e4m3(std::uint8_t code) noexcept {
    const auto magnitude = code & 127u;
    const auto exponent = magnitude >> 3;
    const auto fraction = magnitude & 7u;
    float x;
    if (magnitude == 127) x = std::numeric_limits<float>::quiet_NaN();
    else if (!exponent) x = static_cast<float>(fraction) / 512.0f;
    else x = std::bit_cast<float>(static_cast<std::uint32_t>(((exponent + 120u) << 23) | (fraction << 20)));
    return code & 128 ? -x : x;
}

namespace {

template<bool Encode>
void transform(Spec s, std::span<const float> src, std::span<const std::uint8_t> codes,
               std::span<const Scale> scales, std::span<float> dst, std::span<std::uint8_t> bytes) {
    const auto count = Encode ? src.size() : dst.size();
    const auto stride = s.elements_per_token();
    detail::require(count && count % stride == 0, "expected complete KV tokens");
    const auto tokens = count / stride;
    const auto groups = s.groups_per_head();
    const auto shared = scales.size() == s.scales_per_token();
    detail::require(shared || scales.size() == tokens * s.scales_per_token(), "wrong scale count");
    detail::require((Encode ? bytes.size() : codes.size()) == tokens * s.bytes_per_token(),
                    "wrong byte count");
    detail::check_scales(s.format, scales);
    if constexpr (Encode) detail::check_input(src);

    const bool four_bit = detail::packed(s.format);
    for (std::size_t row = 0; row < tokens * s.heads; ++row) {
        const auto base = row * row_bytes(s);
        const auto offset = (shared ? row % s.heads : row) * groups;
        for (std::size_t g = 0; g < groups; ++g) {
            const auto scale = scales[offset + g];
            const auto begin = g * s.group_size;
            const auto end = begin + std::min<std::size_t>(s.group_size, s.channels - begin);
            for (auto d = begin; d < end; ++d) {
                const auto i = row * s.channels + d;
                const auto j = base + (four_bit ? d / 2 : d);
                if constexpr (Encode) {
                    const auto code = detail::encode(src[i], s.format, scale);
                    if (four_bit && (d & 1)) bytes[j] |= static_cast<std::uint8_t>(code << 4);
                    else bytes[j] = code;
                } else {
                    const auto code = four_bit ? static_cast<std::uint8_t>((codes[j] >> (4 * (d & 1))) & 15)
                                               : codes[j];
                    dst[i] = detail::decode(code, s.format, scale);
                }
            }
        }
    }
}

} // namespace

void quantize(Spec s, std::span<const float> input, std::span<const Scale> scales,
              std::span<std::uint8_t> bytes) {
    transform<true>(s, input, {}, scales, {}, bytes);
}

void dequantize(Spec s, std::span<const std::uint8_t> bytes, std::span<const Scale> scales,
                std::span<float> output) {
    transform<false>(s, {}, bytes, scales, output, {});
}

} // namespace kvcal
