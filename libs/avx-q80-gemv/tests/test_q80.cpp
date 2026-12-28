// SPDX-License-Identifier: MIT
#include "avx_q80_gemv.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string_view>
#include <vector>

namespace {
using namespace q80;
static_assert(QK8_0 == 32 && sizeof(BlockQ8_0) == 34 && offsetof(BlockQ8_0, qs) == 2);

[[noreturn]] void fail(const char* expr, int line) {
    std::fprintf(stderr, "line %d failed: %s\n", line, expr);
    std::exit(1);
}
#define CHECK(expr) do { if (!(expr)) fail(#expr, __LINE__); } while (false)

bool same(float a, float b) {
    return std::bit_cast<std::uint32_t>(a) == std::bit_cast<std::uint32_t>(b);
}

float half_reference(std::uint16_t h) {
    const int exponent = (h >> 10) & 31;
    const int mantissa = h & 1023;
    const float magnitude = exponent == 0 ? std::ldexp(static_cast<float>(mantissa), -24)
        : std::ldexp(static_cast<float>(1024 + mantissa), exponent - 25);
    return (h & 0x8000) ? -magnitude : magnitude;
}

void test_scales(Backend backend) {
    BlockQ8_0 w{}, x{};
    w.qs[0] = x.qs[0] = 1;
    x.d = 0x3c00;
    float values[32]{};
    for (unsigned h = 0; h < 65536; ++h) {
        w.d = static_cast<std::uint16_t>(h);
        CHECK(dequantize_q8_0(&w, 32, values));
        if ((h & 0x7c00) == 0x7c00) {
            if (h & 1023) CHECK(std::isnan(values[0]));
            else CHECK(std::isinf(values[0]));
        } else {
            const float expected = half_reference(w.d);
            CHECK(same(values[0], expected));
            CHECK(dot_q8_0_q8_0(&w, &x, 1, backend) == expected);
        }
    }
    // All positive finite binary16 values and midpoints (including the
    // subnormal/normal boundary) can be reached through the peak / 127 rule.
    std::fill_n(values, 32, 0.0f);
    for (std::uint16_t h = 1; h < 0x7c00; ++h) {
        const float d = half_reference(h);
        values[0] = d * 127.0f;
        CHECK(quantize_q8_0(values, 32, &w, backend));
        CHECK(w.d == h && w.qs[0] == 127);
        if (h == 0x7bff) break;
        values[0] = (d + half_reference(static_cast<std::uint16_t>(h + 1))) * 63.5f;
        CHECK(quantize_q8_0(values, 32, &w, backend));
        CHECK(w.d == h + (h & 1));
    }
}

void test_integer(Backend backend) {
    BlockQ8_0 w{}, x{};
    w.d = x.d = 0x3c00;
    for (int a = -128; a < 128; ++a) {
        std::fill_n(w.qs, 32, static_cast<std::int8_t>(a));
        for (int b = -128; b < 128; ++b) {
            std::fill_n(x.qs, 32, static_cast<std::int8_t>(b));
            const int expected = 32 * a * b;
            CHECK(dot_block_q8_0(w, x, Backend::Scalar) == expected);
            CHECK(dot_block_q8_0(w, x, backend) == expected);
            CHECK(dot_q8_0_q8_0(&w, &x, 1, backend) == static_cast<float>(expected));
        }
    }
    w.d = 0;
    CHECK(dot_q8_0_q8_0(&w, &x, 1, backend) == 0);
}

void test_quantization(Backend backend) {
    constexpr std::size_t n = 512;
    std::mt19937 random(123);
    std::uniform_real_distribution<float> value(-1, 1);
    std::vector<float> src(n * 32), decoded(src.size());
    std::vector<BlockQ8_0> blocks(n), ref(n);
    src[32] = 127;
    src[33] = -0.5f;
    src[34] = 32.5f;
    src[35] = std::nextafter(0.5f, 0.0f);
    src[36] = -std::numeric_limits<float>::denorm_min();
    for (std::size_t k = 2; k < n; ++k) {
        const float range = std::ldexp(1.0f, static_cast<int>(k % 52) - 30);
        for (std::size_t i = 0; i < 32; ++i) src[k * 32 + i] = value(random) * range;
    }
    CHECK(quantize_q8_0(src.data(), src.size(), ref.data(), Backend::Scalar));
    CHECK(quantize_q8_0(src.data(), src.size(), blocks.data(), backend));
    CHECK(std::memcmp(blocks.data(), ref.data(), n * sizeof(BlockQ8_0)) == 0);
    CHECK(blocks[0].d == 0);
    for (auto q : blocks[0].qs) CHECK(q == 0);
    CHECK(blocks[1].d == 0x3c00 && blocks[1].qs[1] == -1 &&
          blocks[1].qs[2] == 33 && blocks[1].qs[3] == 0);
    CHECK(dequantize_q8_0(blocks.data(), src.size(), decoded.data()));
    for (std::size_t k = 0; k < n; ++k) {
        float peak = 0;
        for (std::size_t i = 0; i < 32; ++i) peak = std::max(peak, std::abs(src[32 * k + i]));
        const float d = std::max(peak / 127.0f, 0x1p-24f);
        // Half a code step plus scale storage error and reciprocal rounding.
        const float bound = 0.50002f * d + 127 * std::abs(d - half_reference(blocks[k].d));
        for (std::size_t i = k * 32; i < (k + 1) * 32; ++i) {
            CHECK(blocks[k].qs[i % 32] >= -127);
            CHECK(std::abs(decoded[i] - src[i]) <= bound);
        }
    }
    for (float invalid : {std::numeric_limits<float>::infinity(), -1.0e9f,
                          std::numeric_limits<float>::quiet_NaN()}) {
        for (std::size_t i = 0; i < 32; ++i) {
            src[i] = invalid;
            CHECK(!quantize_q8_0(src.data(), 32, blocks.data(), backend));
            src[i] = 0;
        }
    }
}

void check_oracle(const BlockQ8_0* w, const BlockQ8_0* x, std::size_t blocks, float actual) {
    std::vector<float> a(blocks * 32), b(blocks * 32);
    CHECK(dequantize_q8_0(w, a.size(), a.data()));
    CHECK(dequantize_q8_0(x, b.size(), b.data()));
    double sum = 0, magnitude = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double product = static_cast<double>(a[i]) * b[i];
        sum += product;
        magnitude += std::abs(product);
    }
    const double tolerance = std::numeric_limits<float>::epsilon() *
                             static_cast<double>(blocks + 5) * magnitude;
    CHECK(std::abs(actual - sum) <= tolerance);
}

void test_shape(Backend backend, std::size_t rows, std::size_t blocks, bool padded) {
    const auto ws = blocks + (padded ? 3 : 0);
    const auto xs = blocks + (padded ? 1 : 0);
    const auto ys = rows + (padded ? 5 : 0);
    const auto cols = blocks * 32;
    std::mt19937 rng(static_cast<unsigned>(rows + 13 * blocks));
    std::vector<BlockQ8_0> w(rows * ws), x(16 * xs);
    for (auto* data : {&w, &x}) {
        for (auto& v : *data) {
            v.d = static_cast<std::uint16_t>(0x1500 + rng() % 0x2a00);
            if (rng() % 3 == 0) v.d |= 0x8000;
            for (auto& q : v.qs) q = static_cast<std::int8_t>(static_cast<int>(rng() % 255) - 127);
        }
    }
    w[0].qs[0] = -128;
    if (rows > 1) std::fill_n(w.data() + ws, blocks, BlockQ8_0{});
    if (blocks > 1) {
        x[1].d = 1;
        w[1].d = 0x83ff;
    }
    const MatrixViewQ8_0 weights{w.data(), rows, cols, ws};
    constexpr float sentinel = -0x1p90f;
    std::vector<float> result(16 * ys + 1), ref(16 * ys + 1);
    for (bool full : {false, true}) {
        if (full) {
            x[0].qs[0] = -128;
            for (std::size_t i = 0; i < x.size(); i += 5) x[i].qs[31] = -128;
        }
        for (std::size_t m = 1; m <= 16; ++m) {
            const MatrixViewQ8_0 inputs{x.data(), m, cols, xs};
            std::fill(result.begin(), result.end(), sentinel);
            std::fill(ref.begin(), ref.end(), sentinel);
            CHECK(gemm_q8_0_f32(weights, inputs, ref.data(), ys, Backend::Scalar));
            CHECK(gemm_q8_0_f32(weights, inputs, result.data(), ys, backend));
            for (std::size_t i = 0; i < result.size(); ++i) {
                if (i >= m * ys || i % ys >= rows) CHECK(result[i] == sentinel);
                else CHECK(same(result[i], ref[i]));
            }
            for (std::size_t r = 0; r < rows; ++r) {
                const auto* a = w.data() + r * ws;
                const auto* b = x.data() + (m - 1) * xs;
                const float actual = result[(m - 1) * ys + r];
                CHECK(same(dot_q8_0_q8_0(a, b, blocks, backend), actual));
                check_oracle(a, b, blocks, actual);
                for (std::size_t k = 0; k < blocks; ++k) {
                    int sum = 0;
                    for (std::size_t j = 0; j < 32; ++j) sum += a[k].qs[j] * b[k].qs[j];
                    CHECK(dot_block_q8_0(a[k], b[k], backend) == sum);
                }
            }
        }
    }
}

void test_contract(Backend backend) {
    BlockQ8_0 block{};
    float y[32]{};
    CHECK(quantize_q8_0(nullptr, 0, nullptr, backend));
    CHECK(dequantize_q8_0(nullptr, 0, nullptr));
    CHECK(!quantize_q8_0(y, 31, &block, backend));
    CHECK(!quantize_q8_0(nullptr, 32, &block, backend));
    CHECK(!dequantize_q8_0(&block, 33, y));
    CHECK(dot_q8_0_q8_0(nullptr, nullptr, 0, backend) == 0);
    CHECK(std::isnan(dot_q8_0_q8_0(&block, nullptr, 1, backend)));
    const MatrixViewQ8_0 view{&block, 1, 32, 1};
    CHECK(!gemm_q8_0_f32(view, {&block, 0, 32, 1}, y, 1, backend));
    CHECK(!gemm_q8_0_f32(view, {&block, 17, 32, 1}, y, 1, backend));
    CHECK(!gemm_q8_0_f32(view, {&block, 1, 64, 2}, y, 1, backend));
    CHECK(!gemm_q8_0_f32(view, {&block, 1, 32, 0}, y, 1, backend));
    CHECK(!gemm_q8_0_f32(view, view, y, 0, backend));
    CHECK(!gemm_q8_0_f32(view, view, nullptr, 1, backend));
    CHECK(!gemm_q8_0_f32({nullptr, 1, 32, 1}, view, y, 1, backend));
    CHECK(!gemm_q8_0_f32({&block, 2, 32, SIZE_MAX}, view, y, 2, backend));
    CHECK(!gemm_q8_0_f32({&block, 1, 9, 1}, {&block, 1, 9, 1}, y, 1, backend));
    CHECK(gemm_q8_0_f32({nullptr, 0, 32, 0}, view, nullptr, 0, backend));
    std::fill_n(y, 32, 1.0f);
    CHECK(gemm_q8_0_f32({nullptr, 5, 0, 0}, {nullptr, 2, 0, 0}, y, 6, backend));
    for (int i = 0; i < 32; ++i) CHECK(y[i] == (i < 12 && i % 6 < 5 ? 0 : 1));
}

void test_gemv_and_batch(Backend backend) {
    // The only -128 is in the last byte of the last activation. Check that
    // the range scan includes it, even at the end of a partial K panel.
    constexpr std::size_t rows = 5, m = 16, k = 65 * QK8_0;
    std::vector<float> weights(rows * k), inputs(m * k);
    std::vector<BlockQ8_0> w(rows * k / QK8_0), x(m * k / QK8_0);
    for (std::size_t r = 0; r < rows; ++r) weights[(r + 1) * k - 1] = -127.0f;
    for (std::size_t i = 0; i < m; ++i) inputs[(i + 1) * k - 1] = 127.0f;
    CHECK(quantize_q8_0(weights.data(), weights.size(), w.data(), backend));
    CHECK(quantize_q8_0(inputs.data(), inputs.size(), x.data(), backend));
    x.back().qs[31] = -128;
    float y[rows * m]{};
    for (std::size_t count : {std::size_t{1}, m}) {
        CHECK(gemm_q8_0_f32({w.data(), rows, k, k / QK8_0}, {x.data(), count, k, k / QK8_0},
                            y, rows, backend));
        for (std::size_t i = 0; i < rows * count; ++i)
            CHECK(y[i] == (i / rows == m - 1 ? 127 * 128 : -127 * 127));
    }
}
}  // namespace

int main(int argc, char** argv) {
    using namespace q80;
    CHECK(argc == 2);
    const auto selected = resolve();
    CHECK(available(selected) && selected != Backend::Auto);
    CHECK(selected == (available(Backend::AVX_VNNI) ? Backend::AVX_VNNI :
                       available(Backend::AVX2) ? Backend::AVX2 : Backend::Scalar));
    for (auto backend : {Backend::Auto, Backend::Scalar, Backend::AVX2, Backend::AVX_VNNI}) {
        if (std::string_view(argv[1]) != name(backend)) continue;
        if (!available(backend)) {
            CHECK(resolve(backend) == Backend::Scalar);
            std::printf("%s unavailable on this build or host\n", name(backend));
            return 77;
        }
        CHECK(resolve(backend) == (backend == Backend::Auto ? selected : backend));
        std::printf("Testing %s on %s\n", name(backend), name(resolve(backend)));
        test_contract(backend);
        test_scales(backend);
        test_integer(backend);
        test_quantization(backend);
        test_gemv_and_batch(backend);
        test_shape(backend, 1, 1, false);
        test_shape(backend, 3, 2, true);
        test_shape(backend, 4, 1, false);
        test_shape(backend, 5, 9, true);
        test_shape(backend, 10, 64, false);
        test_shape(backend, 11, 65, true);
        test_shape(backend, 16, 128, false);
        test_shape(backend, 7, 137, true);
        return 0;
    }
    return 1;
}
