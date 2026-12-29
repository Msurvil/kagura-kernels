// SPDX-License-Identifier: MIT
#include "avx_fp8_gemv.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <string_view>
#include <vector>

namespace {
using namespace avx_fp8;
using Byte = std::uint8_t;
constexpr float nan_value = std::numeric_limits<float>::quiet_NaN();
constexpr float inf = std::numeric_limits<float>::infinity();
constexpr Backend backends[]{Backend::Scalar, Backend::Auto, Backend::AVX2};

[[noreturn]] void fail(int line, const char* assertion) {
    std::fprintf(stderr, "test_fp8.cpp line %d failed: %s\n", line, assertion);
    std::exit(1);
}

#define CHECK(condition) do { if (!(condition)) fail(__LINE__, #condition); } while (false)

// Arithmetic reference independent of the library's binary32 bit construction.
float reference(unsigned code) {
    const int exponent = static_cast<int>((code >> 3) & 15);
    const int fraction = static_cast<int>(code & 7);
    if (exponent == 15 && fraction == 7) return code & 128 ? -nan_value : nan_value;
    const float significand = static_cast<float>(fraction) / 8.0f + (exponent ? 1.0f : 0.0f);
    const float value = std::ldexp(significand, std::max(1, exponent) - 7);
    return code & 128 ? -value : value;
}

void exact(float got, float expected) {
    if (std::isnan(expected)) {
        CHECK(std::isnan(got) && std::signbit(got) == std::signbit(expected));
    } else {
        CHECK(std::bit_cast<std::uint32_t>(got) == std::bit_cast<std::uint32_t>(expected));
    }
}

void conversion() {
    std::array<Byte, 256> codes{};
    std::array<float, 256> values{};
    for (unsigned i = 0; i < 256; ++i) {
        codes[i] = static_cast<Byte>(i);
        exact(decode_e4m3fn(codes[i]), reference(i));
        CHECK(encode_e4m3fn(reference(i)) == i);
    }
    for (auto backend : backends) {
        if (!backend_available(backend)) continue;
        for (unsigned offset = 0; offset < 16; ++offset) {
            const auto input = std::span(codes).subspan(offset);
            auto out = std::span(values).subspan(offset);
            std::fill(out.begin(), out.end(), -999.0f);
            CHECK(decode_e4m3fn(input, out, backend));
            for (unsigned i = offset; i < 256; ++i) exact(values[i], reference(i));
        }
    }
    // Every adjacent finite pair, both signs, one float either side of the tie.
    for (unsigned lower = 0; lower < 126; ++lower) {
        const float mid = (reference(lower) + reference(lower + 1)) / 2.0f;
        for (unsigned sign : {0u, 128u}) {
            const float s = sign ? -1.0f : 1.0f;
            CHECK(encode_e4m3fn(s * std::nextafter(mid, 0.0f)) == sign + lower);
            CHECK(encode_e4m3fn(s * mid) == sign + lower + (lower & 1));
            CHECK(encode_e4m3fn(s * std::nextafter(mid, inf)) == sign + lower + 1);
        }
    }
    CHECK(encode_e4m3fn(inf) == 0x7e);
    CHECK(encode_e4m3fn(-inf) == 0xfe);
    CHECK(encode_e4m3fn(std::numeric_limits<float>::max()) == 0x7e);
    CHECK(encode_e4m3fn(-std::numeric_limits<float>::denorm_min()) == 128);
}

std::size_t blocks(std::size_t size, std::size_t block) {
    return (size + block - 1) / block;
}

void quantization() {
    constexpr std::size_t rows = 129, cols = 257;
    std::vector<float> input(rows * cols);
    std::mt19937 rng(27);
    std::uniform_real_distribution<float> dist(-1, 1);
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t k = 0; k < cols; ++k) {
            input[r * cols + k] = std::ldexp(dist(rng), static_cast<int>(r / 32 + k / 64) - 4);
        }
    }
    for (unsigned block : {0u, 64u, 128u}) {
        const auto br = block ? block : 1;
        const auto bc = block ? block : cols;
        const auto stride = blocks(cols, bc);
        std::vector<float> scales(blocks(rows, br) * stride, nan_value);
        std::vector<float> peaks(scales.size());
        std::vector<Byte> weights(input.size(), 127);
        if (block) {
            CHECK(quantize_block_scaled(input, rows, cols, block, weights, scales));
        } else {
            CHECK(quantize_per_channel(input, rows, cols, weights, scales));
        }
        for (std::size_t i = 0; i < input.size(); ++i) {
            const auto index = (i / cols / br) * stride + (i % cols / bc);
            peaks[index] = std::max(peaks[index], std::abs(input[i]));
            const float recovered = reference(weights[i]) * scales[index];
            // Half an ULP on the normal grid, or the subnormal absolute floor.
            const float bound = std::max(std::abs(input[i]) / 16, scales[index] / 1024);
            CHECK(std::abs(input[i] - recovered) <= 1.00001f * bound);
        }
        for (std::size_t i = 0; i < peaks.size(); ++i) exact(scales[i], peaks[i] / 448);
    }
    const float tiny = std::numeric_limits<float>::denorm_min();
    const float values[]{-0.0f, 0, nan_value, 0, inf, -inf, -448, 1, tiny, 0};
    Byte codes[10]{};
    float scales[5]{};
    CHECK(quantize_per_channel(values, 5, 2, codes, scales));
    CHECK(scales[0] == 1 && codes[0] == 128 && codes[1] == 0);
    CHECK(scales[1] == 1 && codes[2] == 127 && codes[3] == 0);
    CHECK(scales[2] == 1 && codes[4] == 126 && codes[5] == 254);
    CHECK(scales[3] == 1 && codes[6] == 254 && codes[7] == 56);
    CHECK(scales[4] == tiny && reference(codes[8]) * tiny == tiny);
    CHECK(quantize_block_scaled(values, 5, 2, 64, codes, scales));
    CHECK(scales[0] == 1 && codes[2] == 127 && codes[4] == 126 && codes[5] == 254);
}

void validation() {
    std::array<Byte, 6> weights{};
    std::array<float, 2> scales{1, 1};
    std::array<float, 6> input{};
    std::array<float, 2> output{17, 17};
    const MatrixViewFP8 row{2, 3, 1, 3, weights, scales};
    const MatrixViewFP8 block{2, 3, 64, 64, weights, scales};
    CHECK(row.valid() && block.valid());
    CHECK(!MatrixViewFP8{}.valid());
    std::array<float, 17 * 3> large_input{};
    std::array<float, 17 * 2> large_output{};
    CHECK(!gemv_fp8_per_channel(row, large_input, large_output, 17));
    auto bad = row;
    bad.rows = 0;
    CHECK(!bad.valid());
    bad = row;
    bad.cols = bad.block_cols = 0;
    CHECK(!bad.valid());
    bad = row;
    bad.rows = std::numeric_limits<std::size_t>::max();
    CHECK(!bad.valid());
    bad = block;
    bad.block_cols = 128;
    CHECK(!bad.valid());
    bad = block;
    bad.block_cols = bad.block_rows = 0;
    CHECK(!bad.valid());
    bad = row;
    bad.scales = std::span(scales).first(1);
    CHECK(!bad.valid());
    bad = block;
    bad.weights = std::span(weights).first(5);
    CHECK(!bad.valid());
    CHECK(!gemv_fp8_block_scaled(bad, input, output));
    CHECK(!gemv_fp8_block_scaled(row, input, output));
    CHECK(!gemv_fp8_per_channel(block, input, output));
    CHECK(!gemv_fp8_per_channel(row, input, output, 0));
    CHECK(!gemv_fp8_per_channel(row, std::span(input).first(2), output));
    CHECK(!gemv_fp8_per_channel(row, input, output, 2));
    CHECK(!gemv_fp8_per_channel(row, input, output, 1, static_cast<Backend>(99)));
    CHECK(!decode_e4m3fn(weights, output));
    CHECK(!quantize_per_channel(input, 2, 3, weights, std::span(scales).first(1)));
    CHECK(!quantize_block_scaled(input, 2, 3, 32, weights, scales));
    CHECK(!quantize_block_scaled(std::span(input).first(5), 2, 3, 64, weights, scales));
    if (!backend_available(Backend::AVX2)) {
        CHECK(!gemv_fp8_per_channel(row, input, output, 1, Backend::AVX2));
        CHECK(!decode_e4m3fn(std::span(weights).first(2), output, Backend::AVX2));
    }
    CHECK(output[0] == 17 && output[1] == 17 && scales[0] == 1 && scales[1] == 1);
}

void edges() {
    for (auto backend : backends) {
        if (!backend_available(backend)) continue;
        // Scaling before the product keeps these unscaled products from overflowing.
        std::array<Byte, 16> large_codes;
        large_codes.fill(126);
        std::array<float, 16> large_x;
        large_x.fill(std::ldexp(1.0f, 125));
        float tiny_scale[]{std::ldexp(1.0f, -125)};
        float result[1]{};
        CHECK(gemv_fp8_per_channel({1, 16, 1, 16, large_codes, tiny_scale},
                                   large_x, result, 1, backend));
        CHECK(result[0] == 448 * 16);

        std::vector<Byte> codes(4 * 129, 56); // +1
        std::vector<float> x(129, 1.0f);
        float y[4]{};
        codes[5] = 127;
        codes[129 + 128] = 255;
        float scales[]{-0.0f, 1, nan_value, 2};
        CHECK(gemv_fp8_per_channel({4, 129, 1, 129, codes, scales}, x, y, 1, backend));
        CHECK(y[0] == 0 && std::isnan(y[1]) && std::isnan(y[2]) && y[3] == 258);
        scales[0] = 1;
        CHECK(gemv_fp8_per_channel({4, 129, 1, 129, codes, scales}, x, y, 1, backend));
        CHECK(std::isnan(y[0]));

        float factors[]{0, 3};
        x[0] = nan_value;
        const MatrixViewFP8 block{4, 129, 128, 128, codes, factors};
        CHECK(gemv_fp8_block_scaled(block, x, y, 1, backend));
        CHECK(y[0] == 3 && std::isnan(y[1]) && y[2] == 3 && y[3] == 3);
        factors[0] = 1;
        CHECK(gemv_fp8_block_scaled(block, x, y, 1, backend));
        CHECK(std::isnan(y[3]));
        factors[0] = 0;
        factors[1] = nan_value;
        CHECK(gemv_fp8_block_scaled(block, x, y, 1, backend));
        CHECK(std::isnan(y[0]));
    }
}

double reference_dot(const MatrixViewFP8& w, const float* x, std::size_t row) {
    const auto first = (row / w.block_rows) * blocks(w.cols, w.block_cols);
    double total = 0;
    for (std::size_t k = 0; k < w.cols; ++k) {
        const double scale = w.scales[first + k / w.block_cols];
        if (scale != 0)
            total += reference(w.weights[row * w.cols + k]) * scale * x[k];
    }
    return total;
}

void check_result(float got, double expected, const MatrixViewFP8& w,
                  std::size_t m, std::size_t index) {
    const double tol = 1.0e-6 * std::sqrt(static_cast<double>(w.cols)) +
                       5.0e-6 * std::abs(expected);
    if (!(std::abs(got - expected) <= tol)) {
        std::fprintf(stderr, "%zux%zu block %zu M=%zu output %zu: %.9g vs %.9g (tol %.3g)\n",
                     w.rows, w.cols, w.block_rows, m, index, got, expected, tol);
        fail(__LINE__, "parity");
    }
}

void parity(std::size_t rows, std::size_t cols, bool all_batches) {
    std::mt19937 rng(127);
    std::uniform_real_distribution<float> dist(-1, 1);
    std::vector<Byte> codes(rows * cols);
    std::vector<float> input(16 * cols);
    for (auto& code : codes) {
        code = static_cast<Byte>(rng());
        if ((code & 127) == 127) --code;
    }
    for (auto& v : input) v = dist(rng);
    const bool avx2 = backend_available(Backend::AVX2);
    for (unsigned block : {0u, 64u, 128u}) {
        const auto br = block ? block : 1;
        const auto bc = block ? block : cols;
        std::vector<float> scales(blocks(rows, br) * blocks(cols, bc));
        for (auto& s : scales) s = (1.5f + dist(rng)) / 512;
        const MatrixViewFP8 w{rows, cols, br, bc, codes, scales};
        const auto multiply = block ? gemv_fp8_block_scaled : gemv_fp8_per_channel;
        for (unsigned m = 1; m <= 16; ++m) {
            if (!all_batches && (m & (m - 1))) continue;
            std::vector<float> scalar(rows * m, nan_value);
            std::vector<float> other(rows * m, nan_value);
            const auto x = std::span(input).first(cols * m);
            CHECK(multiply(w, x, scalar, m, Backend::Scalar));
            CHECK(multiply(w, x, other, m, avx2 ? Backend::AVX2 : Backend::Auto));
            for (std::size_t i = 0; i < scalar.size(); ++i) {
                check_result(other[i], scalar[i], w, m, i);
                const auto r = i % rows;
                if (all_batches || r == 0 || r == rows - 1 || r == 128) {
                    const auto ref = reference_dot(w, x.data() + (i / rows) * cols, r);
                    check_result(scalar[i], ref, w, m, i);
                    check_result(other[i], ref, w, m, i);
                }
            }
            if (all_batches && avx2) {
                CHECK(multiply(w, x, scalar, m, Backend::Auto));
                CHECK(scalar == other);
            }
        }
    }
}
} // namespace

int main(int argc, char** argv) {
    CHECK(argc == 2);
    const std::string_view suite(argv[1]);
    if (suite == "conversion") conversion();
    else if (suite == "quantization") quantization();
    else if (suite == "validation") validation();
    else if (suite == "edges") edges();
    else if (suite == "tails") {
        for (std::size_t k = 1; k <= 33; ++k) parity(3, k, true);
        parity(65, 127, true);
        parity(129, 257, true);
    } else if (suite == "medium") parity(1024, 1024, false);
    else if (suite == "large") parity(4096, 4096, false);
    else fail(__LINE__, "unrecognized suite");
}
