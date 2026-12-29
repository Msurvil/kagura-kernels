// SPDX-License-Identifier: MIT
#include "mxfp8/mxfp8.hpp"
#include "registers.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string_view>
#include <vector>

namespace {
using namespace mxfp8;

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "line %d failed: %s\n", __LINE__, #expr); std::exit(1); \
} } while (false)

static_assert(decode_e4m3(1) == 0x1p-9f && decode_e4m3(126) == 448);
static_assert(encode_e4m3(-448) == 254 && encode_e4m3(0x1p-10f) == 0);
static_assert(to_bf16(dequantize_value(1, 127)) == 0x3b00);
static_assert(to_bf16(-0.0f) == 0x8000 && from_bf16(0x3f80) == 1);

void layout() {
    std::array<BlockMXFP8, 2> blocks{};
    blocks[1].values[0] = 45;
    blocks[0].scale = 127;
    const auto bytes = std::as_bytes(std::span(blocks));
    CHECK(bytes.size() == 66 && bytes[32] == std::byte{127} && bytes[33] == std::byte{45});
    CHECK(sizeof(BlockMXFP8) == 33 && alignof(BlockMXFP8) == 1);
}

void e4m3_codes() {
    for (unsigned i = 0; i < 256; ++i) {
        const auto code = static_cast<std::uint8_t>(i);
        const float value = decode_e4m3(code);
        const int exponent = (i >> 3) & 15;
        const int mantissa = i & 7;
        if ((i & 127) == 127) {
            CHECK(std::isnan(value));
        } else {
            const float mag = exponent ? std::ldexp(1.0f + mantissa / 8.0f, exponent - 7)
                                       : std::ldexp(static_cast<float>(mantissa), -9);
            CHECK(value == (i < 128 ? mag : -mag));
        }
        CHECK(bool(std::signbit(value)) == (i >= 128));
        CHECK(encode_e4m3(value) == code);
    }
    CHECK(decode_e4m3(0xfe) == -448 && decode_e4m3(7) == 7.0f / 512);
}

void rounding() {
    for (int lo = 0; lo < 126; ++lo) {
        const float a = decode_e4m3(static_cast<std::uint8_t>(lo));
        const float b = decode_e4m3(static_cast<std::uint8_t>(lo + 1));
        const float mid = (a + b) * 0.5f;
        CHECK(encode_e4m3(std::nextafter(mid, a)) == lo);
        CHECK(encode_e4m3(std::nextafter(mid, b)) == lo + 1);
        CHECK(encode_e4m3(mid) == lo + (lo & 1));
        CHECK(encode_e4m3(-mid) == 128 + lo + (lo & 1));
    }
    CHECK(encode_e4m3(std::numeric_limits<float>::infinity()) == 126);
    CHECK(encode_e4m3(-1e20f) == 254);
    CHECK(to_bf16(1.0f + 0x1p-8f) == 0x3f80);
    CHECK(to_bf16(1.0f + 3 * 0x1p-8f) == 0x3f82);
    CHECK(to_bf16(-0x1p-134f) == 0x8000);
    CHECK(to_bf16(3 * 0x1p-134f) == 2);
}

void scales() {
    for (int s = 0; s < 255; ++s) {
        const auto scale = static_cast<std::uint8_t>(s);
        CHECK(decode_e8m0(scale) == std::ldexp(1.0f, s - 127));
        CHECK(dequantize_value(0x38, scale) == decode_e8m0(scale));
    }
    CHECK(std::isnan(decode_e8m0(255)));
    CHECK(std::isnan(dequantize_value(0, 255)));
    CHECK(dequantize_value(1, 0) == 0x1p-136f);
    CHECK(dequantize_value(0x7e, 246) == 0x1.cp127f);
    CHECK(std::isinf(dequantize_value(0x7e, 247)));
    CHECK(to_bf16(dequantize_value(0xfe, 254)) == 0xff80);
    CHECK(to_bf16(dequantize_value(0x01, 3)) == 1);
}

void block_quantization() {
    std::array<float, 32> x{}, restored{};
    x[1] = -0.0f;
    BlockMXFP8 w = quantize(x);
    CHECK(w.scale == 0 && w.values[0] == 0 && w.values[1] == 128);
    for (int e = -126; e <= 127; ++e) {
        x[0] = std::ldexp(1.0f, e);
        w = quantize(x);
        CHECK(w.scale == (e < -119 ? 0 : e + 119));
        dequantize(w, restored);
        CHECK(restored[0] == x[0] && std::signbit(restored[1]));
    }
    x[0] = 480.0f;
    x[1] = -0x1p-9f;
    x[2] = std::numeric_limits<float>::quiet_NaN();
    w = quantize(x);
    CHECK(w.scale == 127 && w.values[0] == 126 && w.values[1] == 129);
    CHECK((w.values[2] & 127u) == 127);
    dequantize(w, restored);
    CHECK(restored[0] == 448.0f && restored[1] == x[1] && std::isnan(restored[2]));
    x[0] = -std::numeric_limits<float>::infinity();
    w = quantize(x);
    CHECK(w.scale == 246 && w.values[0] == 254);
}

void register_parity() {
    // Compare the integer device algorithm with floating point scaling and
    // host BF16 rounding. Exercise both halves with unrelated byte patterns.
    for (int s = 0; s <= 255; ++s) {
        for (unsigned i = 0; i < 256; ++i) {
            const auto scale = static_cast<std::uint8_t>(s);
            const auto a = static_cast<std::uint8_t>(i);
            const auto b = static_cast<std::uint8_t>(i * 73 + 21);
            const auto packed = detail::pair_bf16(0xdead0000u | (unsigned(b) << 8) | a, s);
            CHECK((packed & 0xffffu) == to_bf16(dequantize_value(a, scale)));
            CHECK((packed >> 16) == to_bf16(dequantize_value(b, scale)));
            const auto low = 0x3888u | (i << 16) | (unsigned(b) << 24);
            const auto high = 0xfe7e0000u | i | (unsigned(b) << 8);
            const auto words = detail::convert8<std::array<unsigned, 4>>(low, high, s);
            CHECK(words[0] == detail::pair_bf16(low, s));
            CHECK(words[1] == packed && words[2] == packed);
            CHECK(words[3] == detail::pair_bf16(high >> 16, s));
            for (unsigned pos = 0; pos < 4; ++pos) {
                const auto v = (0x38383838u & ~(255u << (pos * 8))) | (i << (pos * 8));
                CHECK(bool(detail::exceptions(v)) == ((i & 127u) < 8 || (i & 127u) == 127u));
            }
        }
    }
}

template<class T>
void reference_test() {
    // This product survives in FP32 but rounds to zero in the BF16 operand.
    std::array<T, 32> unit{};
    if constexpr (std::is_same_v<T, float>) unit[0] = 1.0f;
    else unit[0] = to_bf16(1.0f);
    BlockMXFP8 tiny{};
    tiny.values[0] = 1;
    float result = -1;
    CHECK(reference_gemm(unit.data(), &tiny, &result, 1, 1, 32));
    CHECK(result == (std::is_same_v<T, float> ? 0x1p-136f : 0.0f));

    constexpr int n = 19, k = 96;
    std::array<BlockMXFP8, n * (k / 32)> w{};
    for (int j = 0; j < n; ++j) {
        for (int b = 0; b < k / 32; ++b) {
            auto& block = w[j * (k / 32) + b];
            block.scale = static_cast<std::uint8_t>(126 + b);
            for (int p = 0; p < 32; ++p)
                block.values[p] = encode_e4m3(static_cast<float>((j + 3 * p) % 11 - 5));
        }
    }
    for (const int m : {1, 4, 8, 128}) {
        std::vector<T> x(m * k);
        std::vector<float> y(m * n);
        for (int p = 0; p < m * k; ++p) {
            const auto v = static_cast<float>(p % 7 - 3);
            if constexpr (std::is_same_v<T, float>) x[p] = v;
            else x[p] = to_bf16(v);
        }
        CHECK(reference_gemm(x.data(), w.data(), y.data(), m, n, k));
        for (int i = 0; i < m; ++i) {
            for (int j = 0; j < n; ++j) {
                float expected = 0;
                for (int p = 0; p < k; ++p) {
                    const int a = (i * k + p) % 7 - 3;
                    const int weight = (j + 3 * (p % 32)) % 11 - 5;
                    expected += std::ldexp(static_cast<float>(a * weight), p / 32 - 1);
                }
                CHECK(y[i * n + j] == expected);
            }
        }
    }
}

void invalid_arguments() {
    float v = 5.0f;
    BlockMXFP8 w{};
    CHECK(!reference_gemm(static_cast<const float*>(nullptr), &w, &v, 1, 1, 32));
    CHECK(!reference_gemm(&v, nullptr, &v, 1, 1, 32));
    CHECK(!reference_gemm(&v, &w, nullptr, 1, 1, 32));
    CHECK(!reference_gemm(&v, &w, &v, 1, 1, 33));
    CHECK(!reference_gemm(&v, &w, &v, 1, 0, 32));
    CHECK(!reference_gemm(&v, &w, &v, -1, 1, 32));
    CHECK(!reference_gemm(&v, &w, &v, 1, 1, 0));
    CHECK(v == 5.0f);
}
}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    const std::string_view name(argv[1]);
    if (name == "layout") layout();
    else if (name == "e4m3_codes") e4m3_codes();
    else if (name == "rounding") rounding();
    else if (name == "scales") scales();
    else if (name == "block_quantization") block_quantization();
    else if (name == "register_parity") register_parity();
    else if (name == "reference_fp32") reference_test<float>();
    else if (name == "reference_bf16") reference_test<BFloat16>();
    else if (name == "invalid_arguments") invalid_arguments();
    else return 2;
}
