#include <stgguf/convert.hpp>
#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace stgguf {
namespace {
static_assert(std::numeric_limits<float>::is_iec559 && std::bit_cast<std::uint32_t>(1.0f) == 0x3f800000);

std::uint32_t round_shift(std::uint32_t value, int shift) noexcept {
    const auto truncated = value >> shift;
    const auto midpoint = 1u << (shift - 1);
    const auto rem = value & (2 * midpoint - 1);
    return truncated + (rem > midpoint || (rem == midpoint && (truncated & 1)));
}

// Round a finite magnitude once, allowing a carry from a subnormal into a normal.
template<int mantissa, int bias, std::uint32_t ceiling>
std::uint32_t narrow(std::uint32_t bits) noexcept {
    const int exp = static_cast<int>((bits >> 23) & 255) - 127 + bias;
    const auto fraction = bits & 0x7fffff;
    if (exp <= 0) {
        if (exp < -mantissa) return 0;
        return round_shift(fraction | 0x800000, 24 - mantissa - exp);
    }
    return std::min(ceiling, (static_cast<std::uint32_t>(exp) << mantissa)
                              + round_shift(fraction, 23 - mantissa));
}

float read_value(const std::uint8_t* p, unsigned width) noexcept {
    auto lo = std::uint32_t{p[0]} | (std::uint32_t{p[1]} << 8);
    auto bits = width == 2 ? lo << 16 : lo | (std::uint32_t{p[2]} << 16) | (std::uint32_t{p[3]} << 24);
    return std::bit_cast<float>(bits);
}

void store_half(std::uint8_t* p, std::uint16_t value) noexcept {
    p[0] = static_cast<std::uint8_t>(value);
    p[1] = static_cast<std::uint8_t>(value >> 8);
}

void quantize(const float* block, float peak, Target target, std::uint8_t* out) {
    if (target == Target::q8_0) {
        const float scale = peak / 127.0f;
        const auto half = to_half(scale);
        if (half == 0x7c00) throw std::range_error("Q8_0 scale overflows FP16");
        store_half(out, half);
        // Quantize against the full-precision scale, including when its stored half rounds to zero.
        const float inverse = scale != 0.0f ? 1.0f / scale : 0.0f;
        for (int i = 0; i < 32; ++i) {
            const float scaled = std::isfinite(inverse) ? block[i] * inverse : block[i] / scale;
            auto q = static_cast<int>(std::round(scaled));
            out[i + 2] = static_cast<std::uint8_t>(std::clamp(q, -127, 127));
        }
    } else {
        // MXFP8 uses an E8M0 shared exponent and 32 saturating E4M3FN values.
        const int power = peak == 0 ? -127 : std::max(-127, std::ilogb(peak) - 8);
        out[0] = static_cast<std::uint8_t>(power + 127);
        for (int i = 0; i < 32; ++i) {
            auto bits = std::bit_cast<std::uint32_t>(std::ldexp(block[i], -power));
            out[i + 1] = static_cast<std::uint8_t>(((bits >> 24) & 128) | narrow<3, 7, 126>(bits));
        }
    }
}
} // namespace

std::uint16_t to_half(float value) noexcept {
    auto bits = std::bit_cast<std::uint32_t>(value);
    auto sign = (bits >> 16) & 0x8000;
    auto magnitude = bits & 0x7fffffff;
    if (magnitude > 0x7f800000)
        return static_cast<std::uint16_t>(sign | 0x7e00 | ((bits >> 13) & 511));
    return static_cast<std::uint16_t>(sign | narrow<10, 15, 0x7c00>(bits));
}

std::string_view name(DType type) {
    switch (type) {
    case DType::f32: return "F32";
    case DType::f16: return "F16";
    case DType::bf16: return "BF16";
    case DType::i8: return "I8";
    case DType::u8: return "U8";
    case DType::mxfp8: return "MXFP8";
    case DType::q8_0: return "Q8_0";
    }
    throw std::invalid_argument("unknown dtype");
}

std::uint64_t byte_count(DType type, std::uint64_t elements) {
    unsigned width;
    switch (type) {
    case DType::f32: width = 4; break;
    case DType::f16: case DType::bf16: width = 2; break;
    case DType::i8: case DType::u8: width = 1; break;
    case DType::mxfp8: case DType::q8_0:
        if (elements % 32) throw std::invalid_argument("partial quantization block");
        elements /= 32;
        width = type == DType::q8_0 ? 34 : 33;
        break;
    default: throw std::invalid_argument("unknown dtype");
    }
    if (elements > std::numeric_limits<std::uint64_t>::max() / width)
        throw std::overflow_error("tensor size overflow");
    return elements * width;
}

std::size_t convert_chunk(DType source, Target target, std::span<const std::uint8_t> input,
                          std::span<std::uint8_t> output) {
    if (source != DType::f32 && source != DType::bf16)
        throw std::invalid_argument("conversion requires F32 or BF16");
    const unsigned width = source == DType::f32 ? 4u : 2u;
    if (input.size() % width) throw std::invalid_argument("partial input element");
    const auto count = input.size() / width;
    DType type;
    switch (target) {
    case Target::f16: type = DType::f16; break;
    case Target::q8_0: type = DType::q8_0; break;
    case Target::mxfp8: type = DType::mxfp8; break;
    default: throw std::invalid_argument("invalid chunk target");
    }
    const auto size = byte_count(type, count);
    if (output.size() < size) throw std::length_error("output buffer too short");
    if (target == Target::f16) {
        for (std::size_t i = 0; i < count; ++i)
            store_half(output.data() + 2 * i, to_half(read_value(input.data() + width * i, width)));
    } else {
        float block[32];
        for (std::size_t i = 0; i < count; i += 32) {
            float peak = 0;
            for (unsigned j = 0; j < 32; ++j) {
                const auto value = read_value(input.data() + (i + j) * width, width);
                if (!std::isfinite(value)) throw std::range_error("nonfinite block input");
                peak = std::max(peak, std::abs(value));
                block[j] = value;
            }
            quantize(block, peak, target, output.data() + (i / 32) * (target == Target::q8_0 ? 34 : 33));
        }
    }
    return static_cast<std::size_t>(size);
}
} // namespace stgguf
