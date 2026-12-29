#include "detail.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>

namespace qlfr {
namespace {

using Bytes = std::span<std::uint8_t>;
using Values = std::span<const float>;
constexpr auto float_max = std::numeric_limits<float>::max();
static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559);
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

constexpr float power2(int exponent) noexcept {
    if (exponent < -126) {
        return std::bit_cast<float>(std::uint32_t{1} << (exponent + 149));
    }
    return std::bit_cast<float>(static_cast<std::uint32_t>(exponent + 127) << 23);
}

// Positive magnitudes in wire order. The last E4M3FN exponent is finite
// except for the all-ones mantissa.
template<bool fp4>
constexpr auto levels() noexcept {
    constexpr int bits = fp4 ? 1 : 3;
    constexpr int bias = fp4 ? 1 : 7;
    constexpr int unit = 1 << bits;
    std::array<float, fp4 ? 8 : 127> table{};
    for (int code = 0; code < static_cast<int>(table.size()); ++code) {
        const int exp = code >> bits;
        const int significand = (exp ? unit : 0) + code % unit;
        table[code] = static_cast<float>(significand) * power2(std::max(1, exp) - bias - bits);
    }
    return table;
}

template<bool fp4>
constexpr auto grid = levels<fp4>();

template<bool fp4>
int nearest(double x, int last) noexcept {
    // A normalized grid is the leading bits of a binary significand.
    // Lift subnormals by one binade to give them uniform spacing.
    constexpr int bits = fp4 ? 1 : 3;
    constexpr int bias = fp4 ? 1 : 7;
    constexpr int shift = 52 - bits;
    constexpr double normal = power2(1 - bias);
    const bool subnormal = x < normal;
    auto raw = std::bit_cast<std::uint64_t>(subnormal ? x + normal : x);
    raw += (std::uint64_t{1} << (shift - 1)) - 1 + ((raw >> shift) & 1);
    const auto offset = (1023 - bias + static_cast<int>(subnormal)) << bits;
    return std::min(static_cast<int>(raw >> shift) - offset, last);
}

template<bool fp4>
void encode_mx(Values x, Bytes out, double peak) noexcept {
    constexpr auto& table = grid<fp4>;
    // Above the first covering scale every usable value is already in the
    // finer grid. Below it the clipping error of the peak bounds the cost.
    int exponent = std::max(-127, std::ilogb(peak) - (fp4 ? 2 : 8));
    if (table.back() * static_cast<double>(power2(exponent)) < peak) {
        ++exponent;
    }
    double best = std::numeric_limits<double>::infinity();
    detail::MxCodes codes{};
    for (; exponent >= -127; --exponent) {
        const double scale = power2(exponent);
        int last = static_cast<int>(table.size()) - 1;
        while (table[last] * scale > float_max) {
            --last;
        }
        const double clip = std::max(0.0, peak - table[last] * scale);
        if (clip * clip >= best) {
            break;
        }
        const double inverse = 1.0 / scale;
        double cost = 0;
        for (std::size_t i = 0; i < x.size(); ++i) {
            const double magnitude = std::abs(x[i]);
            const int code = nearest<fp4>(magnitude * inverse, last);
            const double error = magnitude - table[code] * scale;
            cost += error * error;
            const int sign = code && x[i] < 0 ? (fp4 ? 8 : 128) : 0;
            codes[i] = static_cast<std::uint8_t>(sign | code);
        }
        if (cost < best) {
            best = cost;
            out[0] = static_cast<std::uint8_t>(exponent + 127);
            if constexpr (fp4) {
                for (std::size_t i = 0; i < block_size / 2; ++i) {
                    out[1 + i] = static_cast<std::uint8_t>(codes[2 * i] | (codes[2 * i + 1] << 4));
                }
            } else {
                std::copy(codes.begin(), codes.end(), out.begin() + 1);
            }
        }
    }
}

template<bool fp4>
Status decode_mx(std::span<const std::uint8_t> bytes, std::span<float> x) noexcept {
    if (bytes[0] == 255) {
        return Status::invalid_data;
    }
    const double scale = power2(bytes[0] - 127);
    for (std::size_t i = 0; i < x.size(); ++i) {
        const int code = fp4 ? ((bytes[1 + i / 2] >> (4 * (i % 2))) & 15) : bytes[1 + i];
        const int mag = code & (fp4 ? 7 : 127);
        if (mag == 127) {
            return Status::invalid_data;
        }
        const double v = grid<fp4>[mag] * scale;
        if (v > float_max) {
            return Status::invalid_data;
        }
        x[i] = static_cast<float>(mag == code ? v : -v);
    }
    return Status::ok;
}

constexpr int max_half = 0x7bff;

constexpr float half_magnitude(int bits) noexcept {
    if (bits < 1024) {
        return static_cast<float>(bits) * power2(-24);
    }
    return std::bit_cast<float>((static_cast<std::uint32_t>(bits) << 13) + (112u << 23));
}

// First nonzero binary16 scale at least x, or one past the end.
int lower_half(double x) noexcept {
    int lo = 1;
    int hi = max_half + 1;
    while (lo < hi) {
        const int mid = (lo + hi) / 2;
        if (half_magnitude(mid) < x) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo;
}

int q8_code(double value, double scale) noexcept {
    const double v = std::clamp(value / scale, -128.0, 127.0);
    return static_cast<int>(v + (v < 0 ? -0.5 : 0.5));
}

void encode_q8(Values x, Bytes out, double peak, [[maybe_unused]] bool simd) noexcept {
    double best = std::numeric_limits<double>::infinity();
    int winner = 0;
    // Consider both signs of the FP16 multiplier: the extra code -128
    // can then be used at either end. For |x/d| <= 127.5 both costs agree.
    const auto evaluate = [&](int bits) {
        const double d = half_magnitude(bits);
        double pos = 0;
        double neg = 0;
        const double inv = 1.0 / d;
        for (float v : x) {
            const double mag = std::abs(v);
            const int q = static_cast<int>(std::min(128.0, mag * inv + 0.5));
            const double full = mag - d * q;
            const double clipped = q == 128 ? mag - 127 * d : full;
            const double a = v < 0 ? full : clipped;
            const double b = v < 0 ? clipped : full;
            pos += a * a;
            neg += b * b;
            if (std::min(pos, neg) >= best) {
                return;
            }
        }
        if (std::min(pos, neg) < best) {
            best = std::min(pos, neg);
            winner = bits | (neg < pos ? 0x8000 : 0);
        }
    };
    const int seed = std::min(max_half, lower_half(peak / 127.0));
    evaluate(seed);
    if (best > 0) {
        evaluate(std::min(max_half, lower_half(peak / 128.0)));
    }
    for (int bits = seed - 1; bits > 0 && best > 0; --bits) {
        const double clip = std::max(0.0, peak - 128.0 * half_magnitude(bits));
        if (clip * clip >= best) {
            break;
        }
        evaluate(bits);
    }

    // If all codes have magnitude <= 63, halving d and doubling the
    // codes preserves every value. In the two lowest exponent bins d/2
    // may be unrepresentable, so search those up to the all-zero point.
    const int end = std::max(lower_half(peak / 63.5),
                             std::min(2048, lower_half(peak * 2)));
    int first = seed + 1;
#ifdef QLFR_AVX2
    if (simd && first >= 1024 && best > 0) {
        first = detail::scan_q8(x, first, end, best, winner);
    }
#endif
    for (int bits = first; bits < end && best > 0; ++bits) {
        const double d = half_magnitude(bits);
        const double inv = 1.0 / d;
        double cost = 0;
        for (std::size_t i = 0; i < x.size(); ++i) {
            const double mag = std::abs(x[i]);
            const int q = static_cast<int>(mag * inv + 0.5);
            const double err = mag - q * d;
            cost += err * err;
            if (cost >= best) {
                break;
            }
        }
        if (cost < best) {
            best = cost;
            winner = bits;
        }
    }
    out[0] = static_cast<std::uint8_t>(winner & 255);
    out[1] = static_cast<std::uint8_t>(winner >> 8);
    const double d = half_magnitude(winner & 0x7fff) * (winner & 0x8000 ? -1.0 : 1.0);
    for (std::size_t i = 0; i < x.size(); ++i) {
        out[2 + i] = static_cast<std::uint8_t>(q8_code(x[i], d));
    }
}

} // namespace

std::size_t encoded_size(Format format, std::size_t rows, std::size_t cols) noexcept {
    constexpr auto limit = std::numeric_limits<std::size_t>::max();
    const auto width = block_bytes(format);
    if (!width || !cols || !rows) {
        return 0;
    }
    const auto blocks = 1 + (cols - 1) / block_size;
    return rows <= limit / width / blocks ? rows * blocks * width : 0;
}

Status quantize_block(Format format, Values values, Bytes bytes) noexcept {
    return detail::encode(format, values, bytes, avx2_fma_available());
}

Status detail::encode(Format format, Values values, Bytes bytes, bool simd) noexcept {
    if (!block_bytes(format)) {
        return Status::invalid_format;
    }
    if (values.empty() || values.size() > block_size || bytes.size() != block_bytes(format)) {
        return Status::size_mismatch;
    }
    if (detail::overlaps(values, bytes)) {
        return Status::overlap;
    }
    double peak = 0;
    for (float x : values) {
        if (!std::isfinite(x)) {
            return Status::invalid_data;
        }
        peak = std::max(peak, std::abs(static_cast<double>(x)));
    }
    std::fill(bytes.begin(), bytes.end(), std::uint8_t{});
    if (peak) {
        switch (format) {
        case Format::mxfp4: encode_mx<true>(values, bytes, peak); break;
        case Format::mxfp8: encode_mx<false>(values, bytes, peak); break;
        case Format::q8_0: encode_q8(values, bytes, peak, simd); break;
        }
    }
    return Status::ok;
}

Status dequantize_block(Format format, std::span<const std::uint8_t> bytes,
                        std::span<float> values) noexcept {
    if (!block_bytes(format)) {
        return Status::invalid_format;
    }
    if (values.empty() || values.size() > block_size || bytes.size() != block_bytes(format)) {
        return Status::size_mismatch;
    }
    if (detail::overlaps(values, bytes)) {
        return Status::overlap;
    }
    switch (format) {
    case Format::mxfp4: return decode_mx<true>(bytes, values);
    case Format::mxfp8: return decode_mx<false>(bytes, values);
    case Format::q8_0: {
        const int bits = bytes[0] | (bytes[1] << 8);
        if ((bits & 0x7fff) > max_half) {
            return Status::invalid_data;
        }
        const float d = half_magnitude(bits & 0x7fff) * (bits & 0x8000 ? -1.0f : 1.0f);
        for (std::size_t i = 0; i < values.size(); ++i) {
            const int code = bytes[i + 2];
            values[i] = d * static_cast<float>(code < 128 ? code : code - 256);
        }
        return Status::ok;
    }
    }
    return Status::invalid_format;
}

} // namespace qlfr
