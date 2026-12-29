#include "check.hpp"
#include "../src/decode_bits.hpp"
#include <mxfp8/mxfp8.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <string_view>
#include <vector>

namespace {
using namespace mxfp8;

static_assert(decode_e4m3fn(0x01) == 0x1p-9f);
static_assert(decode_e4m3fn(0xfe) == -448.0f);
static_assert(encode_e4m3fn(-1.0f) == 0xb8);
static_assert(decode_e8m0(0) == 0x1p-127f);
static_assert(encode_e8m0(1.0f) == 127);
constexpr auto infinity = std::numeric_limits<float>::infinity();
constexpr auto nan_value = std::numeric_limits<float>::quiet_NaN();

float expected_e4(int raw) {
    const int exp = (raw >> 3) & 15;
    const int mant = raw & 7;
    if (exp == 15 && mant == 7) return nan_value;
    const float fraction = static_cast<float>(mant + (exp ? 8 : 0));
    return std::ldexp(raw & 128 ? -fraction : fraction, std::max(exp, 1) - 10);
}

void e4m3_all() {
    for (int raw = 0; raw < 256; ++raw) {
        const auto code = static_cast<Byte>(raw);
        const float value = decode_e4m3fn(code);
        const float expected = expected_e4(raw);
        if (std::isnan(expected)) {
            CHECK(std::isnan(value));
        } else {
            CHECK(std::bit_cast<unsigned>(value) == std::bit_cast<unsigned>(expected));
        }
        CHECK(encode_e4m3fn(value) == code);
    }
}

void e4m3_rounding() {
    for (int i = 0; i < 126; ++i) {
        const float mid = (expected_e4(i) + expected_e4(i + 1)) * 0.5f;
        for (int sign : {0, 128}) {
            const float factor = sign ? -1.0f : 1.0f;
            CHECK(encode_e4m3fn(factor * std::nextafter(mid, 0.f)) == sign + i);
            CHECK(encode_e4m3fn(factor * mid) == sign + i + (i & 1));
            CHECK(encode_e4m3fn(factor * std::nextafter(mid, infinity)) == sign + i + 1);
        }
    }
    CHECK(encode_e4m3fn(449.0f) == 0x7e);
    CHECK(encode_e4m3fn(-infinity) == 0xfe);
    CHECK(encode_e4m3fn(infinity) == 0x7e);
    CHECK(encode_e4m3fn(-std::numeric_limits<float>::denorm_min()) == 0x80);
}

void e8m0_all() {
    for (int raw = 0; raw < 255; ++raw) {
        const float scale = decode_e8m0(static_cast<Byte>(raw));
        CHECK(scale == std::ldexp(1.0f, raw - 127));
        CHECK(encode_e8m0(scale) == raw);
    }
    CHECK(std::isnan(decode_e8m0(255)));
}

void e8m0_encoding() {
    CHECK(encode_e8m0(0.0f) == 0);
    CHECK(encode_e8m0(-0.0f) == 0);
    CHECK(encode_e8m0(0x1p-135f) == 0);
    CHECK(encode_e8m0(1.999f) == 127);
    CHECK(encode_e8m0(2.0f) == 128);
    CHECK(encode_e8m0(std::numeric_limits<float>::max()) == 254);
    CHECK(encode_e8m0(-1.0f) == 255);
    CHECK(encode_e8m0(infinity) == 255);
    CHECK(encode_e8m0(nan_value) == 255);
}

// Exercise the actual register bit transformations even on CPU-only builds.
void register_decode() {
    for (unsigned e = 0; e < 256; ++e) {
        const auto scale = std::bit_cast<float>(detail::scale_bits(e));
        const auto expected_scale = e == 255 ? nan_value : std::ldexp(1.f, static_cast<int>(e) - 127);
        for (int raw = 0; raw < 256; ++raw) {
            const auto packed = 0xf3aa8100u | static_cast<unsigned>(raw);
            const float embedded = std::bit_cast<float>(detail::embedded_bits(packed));
            const float result = (embedded * 0x1p120f) * scale;
            const float expected = expected_e4(raw) * expected_scale;
            if (std::isnan(expected)) {
                CHECK(std::isnan(result));
            } else {
                CHECK(std::bit_cast<unsigned>(result) == std::bit_cast<unsigned>(expected));
            }
        }
    }
}

void quantize_blocks() {
    std::array<float, 96> weights{};
    std::array<Byte, 96> codes{};
    std::array<Byte, 3> scales{};
    weights[0] = -0.0f;
    weights[32] = 1.0f;
    weights[33] = 0x1p-17f;
    weights[63] = -1.99f;
    weights[64] = 4.0f;
    weights[95] = 6.5f;
    quantize(weights, codes, scales);
    CHECK(scales[0] == 0 && scales[1] == 119 && scales[2] == 121);
    CHECK(codes[0] == 128 && codes[31] == 0);
    CHECK(codes[32] == 0x78 && codes[33] == 1 && codes[63] == 0xfe);
    CHECK(codes[64] == 0x78 && codes[95] == 0x7d);
    weights[63] = -1.75f;
    std::array<float, 96> actual{};
    dequantize(codes, scales, actual);
    CHECK(weights == actual);
    CHECK(std::signbit(actual[0]));
}

void extreme_blocks() {
    std::array<float, 64> weights{};
    std::array<Byte, 64> codes{};
    std::array<Byte, 2> scales{};
    weights[0] = 0x1p-136f;
    weights[1] = -0x1p-127f;
    weights[2] = 0x1p-137f;
    weights[32] = std::numeric_limits<float>::max();
    weights[33] = -0x1p127f;
    quantize(weights, codes, scales);
    CHECK(scales[0] == 0 && scales[1] == 246);
    CHECK(codes[0] == 1 && codes[1] == 0xb8 && codes[2] == 0);
    CHECK(codes[32] == 0x7e && codes[33] == 0xf8);
    dequantize(codes, scales, weights);
    CHECK(weights[0] == 0x1p-136f && weights[1] == -0x1p-127f);
    CHECK(weights[32] == 0x1.cp127f && weights[33] == -0x1p127f);
}

void nonfinite() {
    for (float bad : {nan_value, infinity, -infinity}) {
        std::array<float, 64> weights{};
        std::array<Byte, 64> codes{};
        std::array<Byte, 2> scales{};
        weights[7] = bad;
        quantize(weights, codes, scales);
        CHECK(scales[0] == 255 && scales[1] == 0);
        codes[0] = 0;
        codes[32] = 0xff;
        dequantize(codes, scales, weights);
        for (int i = 0; i <= 32; ++i) CHECK(std::isnan(weights[i]));
        CHECK(weights[33] == 0);
    }
}

void split_layout() {
    std::array<Byte, 256> codes{};
    std::array<Byte, 8> scales{0, 1, 119, 127, 128, 129, 130, 131};
    std::array<float, 256> weights{};
    for (int i = 0; i < 256; ++i) codes[i] = static_cast<Byte>(i);
    dequantize(codes, scales, weights);
    for (int i = 0; i < 256; ++i) {
        const float expected = std::ldexp(expected_e4(i), scales[i / 32] - 127);
        CHECK(std::isnan(expected) ? std::isnan(weights[i]) : expected == weights[i]);
    }
}

void rejects(auto action) {
    try {
        action();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("expected invalid_argument");
}

void invalid_inputs() {
    std::array<float, 32> x{};
    std::array<Byte, 32> codes{};
    std::array<Byte, 1> scales{};
    std::array<float, 1> y{};
    constexpr Shape s{1, 1, 32};
    rejects([&] { quantize(std::span(x).first(31), codes, scales); });
    rejects([&] { quantize(x, codes, {}); });
    rejects([&] { dequantize({}, scales, x); });
    for (Shape bad : {Shape{3, 1, 32}, Shape{0, 1, 32}, Shape{1, 0, 32},
                      Shape{1, -1, 32}, Shape{1, 1, 31}, Shape{1, 1, 0}}) {
        CHECK(!bad.valid());
        rejects([&] { gemv_reference(bad, codes, scales, x, y); });
    }
    rejects([&] { gemv_reference(s, {}, scales, x, y); });
    rejects([&] { gemv_reference(s, codes, {}, x, y); });
    rejects([&] { gemv_reference(s, codes, scales, {}, y); });
    rejects([&] { gemv_reference(s, codes, scales, x, {}); });
    rejects([&] { gemv_reference(s, codes, scales, x, y, x); });
}

void gemv(int m, bool fused) {
    constexpr int k = 5120;
    constexpr int n = 13;
    std::vector<Byte> codes(n * k), scales(n * k / 32);
    std::vector<float> x(m * k), y(m * n), residual(m * n);
    for (std::size_t i = 0; i < codes.size(); ++i) {
        codes[i] = static_cast<Byte>((i * 31 + i / k) % 127 + (i % 5 ? 0 : 128));
    }
    for (std::size_t i = 0; i < scales.size(); ++i) scales[i] = static_cast<Byte>(116 + i % 5);
    for (int i = 0; i < m * k; ++i) x[i] = static_cast<float>(i % 29 - 14) / 16.f;
    for (int i = 0; i < m * n; ++i) residual[i] = static_cast<float>(i - 27) * 0.125f;
    gemv_reference({m, n, k}, codes, scales, x, y, fused ? std::span(residual) : std::span<float>{});
    for (int t = 0; t < m; ++t) {
        for (int row = 0; row < n; ++row) {
            float sum = 0;
            for (int col = 0; col < k; ++col) {
                const int i = row * k + col;
                const float w = std::ldexp(expected_e4(codes[i]), scales[i / 32] - 127);
                sum += w * x[t * k + col];
            }
            const int i = t * n + row;
            CHECK(y[i] == (fused ? sum + residual[i] : sum));
        }
    }
    if (fused) {
        gemv_reference({m, n, k}, codes, scales, x, residual, residual);
        CHECK(y == residual);
    }
}

} // namespace

int main(int argc, char** argv) try {
    if (argc != 2) return 1;
    const std::string_view name = argv[1];
    if (name == "e4m3_all") e4m3_all();
    else if (name == "e4m3_rounding") e4m3_rounding();
    else if (name == "e8m0_all") e8m0_all();
    else if (name == "e8m0_encoding") e8m0_encoding();
    else if (name == "register_decode") register_decode();
    else if (name == "quantize_blocks") quantize_blocks();
    else if (name == "extreme_blocks") extreme_blocks();
    else if (name == "nonfinite") nonfinite();
    else if (name == "split_layout") split_layout();
    else if (name == "invalid_inputs") invalid_inputs();
    else if (name == "residual") gemv(5, true);
    else if (name.starts_with("gemv_m") && name.size() == 7) gemv(name.back() - '0', false);
    else return 1;
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
