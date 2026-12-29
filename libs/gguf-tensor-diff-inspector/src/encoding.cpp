#include "detail.hpp"

#include <bit>
#include <cmath>

namespace ggdiff::detail {
namespace {

constexpr std::uint32_t no_id = 0xffffffffu;
constexpr Layout formats[] = {
    {Code::F32, "F32", 1, 4, 0}, {Code::F16, "F16", 1, 2, 1},
    {Code::BF16, "BF16", 1, 2, 30}, {Code::F64, "F64", 1, 8, 28},
    {Code::I8, "I8", 1, 1, 24}, {Code::I16, "I16", 1, 2, 25},
    {Code::I32, "I32", 1, 4, 26}, {Code::I64, "I64", 1, 8, 27},
    {Code::U8, "U8", 1, 1, no_id}, {Code::U16, "U16", 1, 2, no_id},
    {Code::U32, "U32", 1, 4, no_id}, {Code::U64, "U64", 1, 8, no_id},
    {Code::Bool, "BOOL", 1, 1, no_id},
    {Code::E4M3, "F8_E4M3", 1, 1, no_id}, {Code::E5M2, "F8_E5M2", 1, 1, no_id},
    {Code::E8M0, "F8_E8M0", 1, 1, no_id},
    {Code::Q4_0, "Q4_0", 32, 18, 2}, {Code::Q4_1, "Q4_1", 32, 20, 3},
    {Code::Q5_0, "Q5_0", 32, 22, 6}, {Code::Q5_1, "Q5_1", 32, 24, 7},
    {Code::Q8_0, "Q8_0", 32, 34, 8}, {Code::Q8_1, "Q8_1", 32, 36, 9},
    {Code::Q2_K, "Q2_K", 256, 84, 10}, {Code::Q3_K, "Q3_K", 256, 110, 11},
    {Code::Q4_K, "Q4_K", 256, 144, 12}, {Code::Q5_K, "Q5_K", 256, 176, 13},
    {Code::Q6_K, "Q6_K", 256, 210, 14}, {Code::Q8_K, "Q8_K", 256, 292, 15},
    {Code::MXFP4, "MXFP4", 32, 17, 39},
    {Code::MXFP8, "MXFP8", 32, 33, 0x3846584d} // Extension tag MXF8
};

using byte = std::uint8_t;

constexpr std::uint16_t le16(const byte* p) {
    return static_cast<std::uint16_t>(p[0] | (p[1] << 8));
}

constexpr std::uint32_t le32(const byte* p) {
    return le16(p) | (std::uint32_t{le16(p + 2)} << 16);
}

constexpr int signed_byte(byte b) {
    return std::bit_cast<std::int8_t>(b);
}

constexpr float half(const byte* p) {
    const unsigned bits = le16(p);
    const unsigned exp = (bits >> 10) & 31;
    const unsigned mant = bits & 1023;
    if (!exp) {
        const float value = static_cast<float>(mant) * 0x1p-24f;
        return bits & 0x8000 ? -value : value;
    }
    const unsigned exponent = exp == 31 ? 255 : exp + 112;
    return std::bit_cast<float>(((bits & 0x8000) << 16) | (exponent << 23) | (mant << 13));
}

constexpr float e8m0(byte b) {
    if (b == 255) return std::numeric_limits<float>::quiet_NaN();
    return std::bit_cast<float>(b == 0 ? 0x00400000u : (unsigned{b} << 23));
}

constexpr float e4m3(byte b) {
    if ((b & 127) == 127) return std::numeric_limits<float>::quiet_NaN();
    const unsigned exp = (b >> 3) & 15;
    const unsigned mant = b & 7;
    const float value = exp ? std::bit_cast<float>(((exp + 120) << 23) | (mant << 20))
                            : static_cast<float>(mant) * 0x1p-9f;
    return b & 128 ? -value : value;
}

constexpr unsigned nibble(unsigned packed, unsigned high) {
    return (packed >> (4 * high)) & 15;
}

float decode_k(Code code, const byte* p, unsigned i) {
    const unsigned lane = i % 32;
    const unsigned group = i / 32;
    const unsigned shift = 2 * (group % 4);
    const unsigned packed = (i / 128) * 32 + lane;
    if (code == Code::Q2_K) {
        const byte scale = p[i / 16];
        const int q = (p[16 + packed] >> shift) & 3;
        return half(p + 80) * (scale & 15) * static_cast<float>(q) - half(p + 82) * (scale >> 4);
    }
    if (code == Code::Q3_K) {
        const unsigned j = i / 16;
        const int low = static_cast<int>(nibble(p[96 + j % 8], j / 8));
        const int high = (p[104 + j % 4] >> (2 * (j / 4))) & 3;
        const int scale = low + high * 16 - 32;
        const int q = ((p[32 + packed] >> shift) & 3) - ((p[lane] & (1 << group)) ? 0 : 4);
        return half(p + 108) * static_cast<float>(scale * q);
    }
    if (code == Code::Q6_K) {
        const int low = static_cast<int>(nibble(p[i / 128 * 64 + i % 64], (i / 64) % 2));
        const int high = (p[128 + packed] >> shift) & 3;
        const int scale = signed_byte(p[192 + i / 16]);
        return half(p + 208) * static_cast<float>(scale * (low + high * 16 - 32));
    }
    if (code == Code::Q8_K)
        return std::bit_cast<float>(le32(p)) * static_cast<float>(signed_byte(p[4 + i]));

    // Q4_K and Q5_K share eight pairs of 6-bit scales and minima.
    const auto* s = p + 4;
    const int scale = group < 4 ? s[group] & 63
        : (s[group + 4] & 15) | ((s[group - 4] >> 6) << 4);
    const int minimum = group < 4 ? s[group + 4] & 63
        : (s[group + 4] >> 4) | ((s[group] >> 6) << 4);
    const bool five = code == Code::Q5_K;
    const auto* values = p + (five ? 48 : 16);
    unsigned q = nibble(values[group / 2 * 32 + lane], group % 2);
    if (five) q |= ((p[16 + lane] >> group) & 1u) << 4;
    return half(p) * static_cast<float>(scale) * static_cast<float>(q)
         - half(p + 2) * static_cast<float>(minimum);
}

} // namespace

const Layout& layout(std::string_view name) {
    if (name == "F8_E4M3FN") name = "F8_E4M3";
    if (name == "MXFP8_E4M3") name = "MXFP8";
    for (const auto& fmt : formats) if (fmt.name == name) return fmt;
    throw std::runtime_error("unsupported dtype: " + std::string(name));
}

const Layout& gguf_layout(std::uint32_t id) {
    for (const auto& fmt : formats) if (fmt.gguf_id == id && id != no_id) return fmt;
    throw std::runtime_error("unsupported GGUF type: " + std::to_string(id));
}

float decode(Code code, const byte* p, unsigned i) noexcept {
    switch (code) {
    case Code::F32: return std::bit_cast<float>(le32(p));
    case Code::F16: return half(p);
    case Code::BF16: return std::bit_cast<float>(std::uint32_t{le16(p)} << 16);
    case Code::F64: {
        const double x = std::bit_cast<double>(le32(p) | (u64{le32(p + 4)} << 32));
        constexpr double limit = std::numeric_limits<float>::max();
        if (x > limit) return std::numeric_limits<float>::infinity();
        if (x < -limit) return -std::numeric_limits<float>::infinity();
        return static_cast<float>(x);
    }
    case Code::I8: return static_cast<float>(signed_byte(*p));
    case Code::I16: return static_cast<float>(std::bit_cast<std::int16_t>(le16(p)));
    case Code::I32: return static_cast<float>(std::bit_cast<std::int32_t>(le32(p)));
    case Code::I64: return static_cast<float>(std::bit_cast<std::int64_t>(
        le32(p) | (u64{le32(p + 4)} << 32)));
    case Code::U8: return *p;
    case Code::U16: return le16(p);
    case Code::U32: return static_cast<float>(le32(p));
    case Code::U64: return static_cast<float>(le32(p) | (u64{le32(p + 4)} << 32));
    case Code::Bool: return *p != 0;
    case Code::E4M3: return e4m3(*p);
    case Code::E5M2: {
        const byte pair[] = {0, *p};
        return half(pair);
    }
    case Code::E8M0: return e8m0(*p);
    case Code::Q4_0: case Code::Q4_1: case Code::Q5_0: case Code::Q5_1: {
        const bool five = code == Code::Q5_0 || code == Code::Q5_1;
        const bool affine = code == Code::Q4_1 || code == Code::Q5_1;
        const auto* data = p + (affine ? 4 : 2);
        int q = static_cast<int>(nibble(data[(five ? 4 : 0) + i % 16], i / 16));
        if (five) q += ((data[i / 8] >> (i % 8)) & 1) * 16;
        if (!affine) q -= five ? 16 : 8;
        return half(p) * static_cast<float>(q) + (affine ? half(p + 2) : 0.f);
    }
    case Code::Q8_0: case Code::Q8_1:
        return half(p) * static_cast<float>(signed_byte(p[(code == Code::Q8_0 ? 2 : 4) + i]));
    case Code::MXFP4: {
        constexpr float magnitude[] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6};
        const auto q = nibble(p[1 + i % 16], i / 16);
        return e8m0(*p) * (q & 8 ? -magnitude[q & 7] : magnitude[q]);
    }
    case Code::MXFP8: return e8m0(*p) * e4m3(p[1 + i]);
    default: return decode_k(code, p, i);
    }
}

} // namespace ggdiff::detail
