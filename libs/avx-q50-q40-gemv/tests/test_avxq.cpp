// SPDX-License-Identifier: MIT
#include <avxq/gemv.hpp>
#include "../src/internal.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string_view>
#include <vector>

namespace {
using namespace avxq;
using std::size_t;
using Floats = std::array<float, QK>;

#define CHECK(condition) do { if (!(condition)) { \
    std::fprintf(stderr, "line %d failed: %s\n", __LINE__, #condition); \
    std::exit(1); \
} } while (false)

static_assert(sizeof(BlockQ4_0) == 18 && sizeof(BlockQ5_0) == 22);
static_assert(QK == 32 && max_batch == 16);

void half_conversion() {
    for (unsigned bits = 0; bits <= 0xffff; ++bits) {
        const auto h = static_cast<std::uint16_t>(bits);
        const int exponent = static_cast<int>((bits >> 10) & 31);
        const unsigned mantissa = bits & 1023;
        const float f = detail::from_half(h);
        if (exponent == 31) {
            CHECK(mantissa ? std::isnan(f) : std::isinf(f));
        } else {
            const float significand = static_cast<float>(mantissa + (exponent ? 1024 : 0));
            CHECK(std::abs(f) == std::ldexp(significand, std::max(1, exponent) - 25));
            CHECK(detail::to_half(f) == h);
        }
    }
    CHECK(detail::to_half(0x1p-25f) == 0);
    CHECK(detail::to_half(0x1.8p-24f) == 2);
    CHECK(detail::to_half(1.0f + 0x1p-11f) == 0x3c00);
    CHECK(detail::to_half(1.0f + 0x3p-11f) == 0x3c02);
    CHECK(detail::to_half(65504.0f) == 0x7bff);
    CHECK(detail::to_half(65520.0f) == 0x7c00);
}

void patterns() {
    Floats x{}, decoded{};
    for (int i = 0; i < 16; ++i) {
        x[static_cast<size_t>(i)] = static_cast<float>(i - 8);
        x[static_cast<size_t>(i + 16)] = static_cast<float>(7 - i);
    }
    auto four = quantize_q4_0(x);
    CHECK(four.d == 0x3c00);
    for (int i = 0; i < 16; ++i) CHECK(four.qs[i] == i + 16 * (15 - i));
    dequantize(four, decoded);
    CHECK(decoded == x);

    for (size_t i = 0; i < QK; ++i) x[i] = static_cast<float>(i) - 16;
    auto five = quantize_q5_0(x);
    CHECK(five.d == 0x3c00);
    for (int i = 0; i < 16; ++i) CHECK(five.qs[i] == 17 * i);
    CHECK(five.qh[0] == 0 && five.qh[1] == 0 && five.qh[2] == 255 && five.qh[3] == 255);
    dequantize(five, decoded);
    CHECK(decoded == x);
    for (size_t bit = 0; bit < QK; ++bit) {
        five = {};
        five.d = 0xbc00;
        five.qh[bit / 8] = static_cast<std::uint8_t>(1u << (bit % 8));
        dequantize(five, decoded);
        for (size_t i = 0; i < QK; ++i) CHECK(decoded[i] == (bit == i ? 0 : 16));
    }

    x = {127, -127, 0.5f, -0.5f};
    auto eight = quantize_q8_0(x);
    CHECK(eight.d == 0x3c00 && eight.qs[0] == 127 && eight.qs[1] == -127);
    CHECK(eight.qs[2] == 1 && eight.qs[3] == -1);
    x = {16, -16};
    CHECK(quantize_q4_0(x).d == 0xc000 && quantize_q5_0(x).d == 0xbc00);
    x = {};
    four = quantize_q4_0(x);
    five = quantize_q5_0(x);
    eight = quantize_q8_0(x);
    CHECK(four.d == 0 && five.d == 0 && eight.d == 0);
    for (auto q : four.qs) CHECK(q == 0x88);
    for (auto q : five.qs) CHECK(q == 0);
    for (auto q : five.qh) CHECK(q == 255);
    for (auto q : eight.qs) CHECK(q == 0);
}

template<class Block>
void round_trip(const Floats& x, const Block& actual, const Block& scalar, int divisor) {
    CHECK(std::memcmp(&actual, &scalar, sizeof actual) == 0);
    Floats decoded;
    dequantize(actual, decoded);
    float peak = 0;
    for (float v : x) if (std::abs(v) > std::abs(peak)) peak = v;
    const bool activation = divisor == 127;
    const float step = (activation ? std::abs(peak) : -peak) / static_cast<float>(divisor);
    const float scale_error = std::abs(step - detail::from_half(actual.d)) *
                              static_cast<float>(divisor);
    for (size_t i = 0; i < QK; ++i) {
        // Only the positive endpoint of the asymmetric weight codes can clip.
        const bool clips = !activation && x[i] * step > 0 &&
                           std::abs(x[i]) > std::abs(peak) - 0.5f * std::abs(step);
        const float bound = (clips ? 1.0f : 0.5f) * std::abs(step) + scale_error;
        CHECK(std::abs(decoded[i] - x[i]) <= bound + std::abs(peak) * 2e-6f);
    }
}

void quantizers() {
    std::mt19937 rng(496);
    std::uniform_real_distribution<float> sample(-1, 1);
    for (size_t t = 0; t < 2000; ++t) {
        Floats x;
        const float amplitude = std::ldexp(1.0f, static_cast<int>(t % 46) - 30);
        for (auto& v : x) v = amplitude * sample(rng);
        if (t % 3 == 0) x[6] = -(x[30] = amplitude);
        if (t == 1) x.fill(65504.0f);
        round_trip(x, quantize_q4_0(x), detail::pack4(x.data()), 8);
        round_trip(x, quantize_q5_0(x), detail::pack5(x.data()), 16);
        BlockQ8_0 scalar;
        detail::pack8(x.data(), &scalar, 1);
        round_trip(x, quantize_q8_0(x), scalar, 127);
    }
    std::array<float, 2 * QK> src{};
    src.fill(127);
    src[QK] = -254;
    std::array<BlockQ8_0, 3> scratch{};
    CHECK(quantize_q8_0({}, {}) == Status::Ok);
    CHECK(quantize_q8_0(std::span(src).first(33), scratch) == Status::InvalidShape);
    CHECK(quantize_q8_0(src, std::span(scratch).first(1)) == Status::BufferTooSmall);
    CHECK(scratch[0].d == 0);
    CHECK(quantize_q8_0(src, scratch) == Status::Ok);
    CHECK(scratch[0].d == 0x3c00 && scratch[1].d == 0x4000 && scratch[2].d == 0);
    CHECK(scratch[1].qs[0] == -127 && scratch[1].qs[1] == 64);
}

template<class W>
void boundaries(Backend backend) {
    std::array<W, 3> w{};
    std::array<BlockQ8_0, 2> x{};
    std::array<float, 7> y;
    y.fill(-1);
    const MatrixView<W> view{w, 3, QK};
    CHECK(gemm(view, x, y, 0, backend) == Status::InvalidShape);
    CHECK(gemm(view, x, y, 17, backend) == Status::InvalidShape);
    CHECK(gemm(MatrixView<W>{w, 1, 33}, x, y, 1, backend) == Status::InvalidShape);
    CHECK(gemm(MatrixView<W>{w, 4, 32}, x, y, 1, backend) == Status::BufferTooSmall);
    CHECK(gemm(MatrixView<W>{w, std::numeric_limits<size_t>::max(), 64}, x, y, 1, backend)
          == Status::BufferTooSmall);
    CHECK(gemm(view, {}, y, 1, backend) == Status::BufferTooSmall);
    CHECK(gemm(view, x, std::span(y).first(5), 2, backend) == Status::BufferTooSmall);
    CHECK(gemv(view, x, y, static_cast<Backend>(999)) == Status::UnsupportedBackend);
    CHECK(gemm(MatrixView<W>{{}, 0, 0}, {}, {}, 2, backend) == Status::Ok);
    for (float v : y) CHECK(v == -1);

    for (auto& b : x) {
        b.d = 0x3c00;
        std::fill_n(b.qs, QK, static_cast<std::int8_t>(-128));
    }
    auto check_zero = [&] {
        for (size_t i = 0; i < 6; ++i) CHECK(y[i] == 0);
        CHECK(y[6] == -1);
        y.fill(-1);
    };
    CHECK(gemm(MatrixView<W>{{}, 3, 0}, {}, y, 2, backend) == Status::Ok);
    check_zero();
    CHECK(gemm(view, x, y, 2, backend) == Status::Ok);
    check_zero();
    for (auto& b : w) b.d = 0x3c00;
    CHECK(gemm(view, x, y, 2, backend) == Status::Ok);
    for (size_t i = 0; i < 6; ++i) CHECK(y[i] == (sizeof(W) == 18 ? 32768 : 65536));
    for (auto& b : x) b.d = 0;
    CHECK(gemm(view, x, y, 2, backend) == Status::Ok);
    check_zero();
}

template<class W>
void parity(Backend backend, size_t rows, size_t cols) {
    std::mt19937 rng(378);
    std::uniform_real_distribution<float> sample(-3, 3);
    const size_t k = cols / QK;
    std::vector<W> weights(rows * k);
    for (auto& w : weights) {
        Floats src;
        for (auto& v : src) v = sample(rng);
        if constexpr (std::is_same_v<W, BlockQ4_0>) w = quantize_q4_0(src);
        else w = quantize_q5_0(src);
    }
    const MatrixView<W> view{weights, rows, cols};
    std::vector<float> src(max_batch * cols);
    for (auto& v : src) v = sample(rng);
    std::vector<BlockQ8_0> x(max_batch * k);
    CHECK(quantize_q8_0(src, x) == Status::Ok);
    x.front().qs[17] = -128;
    if (k > 1) {
        weights[1].d = 0;
        x.back().d = 1; // smallest positive binary16 subnormal
    }
    std::vector<float> scalar(max_batch * rows);
    CHECK(gemm(view, x, scalar, max_batch, Backend::Scalar) == Status::Ok);
    for (size_t m = 1; m <= max_batch; ++m) {
        std::vector<float> result(rows * m + 1, -99999);
        const auto input = std::span(x).first(m * k);
        const auto status = m == 1 ? gemv(view, input, result, backend)
                                   : gemm(view, input, result, m, backend);
        CHECK(status == Status::Ok && result.back() == -99999);
        for (size_t i = 0; i < m * rows; ++i) CHECK(result[i] == scalar[i]);
    }

    // Independent oracle on unpacked FP32 samples, with a double accumulator.
    for (size_t m = 0; m < max_batch; ++m) {
        for (size_t r = 0; r < rows; ++r) {
            double sum = 0, magnitude = 0;
            for (size_t b = 0; b < k; ++b) {
                Floats a, w;
                dequantize(x[m * k + b], a);
                dequantize(weights[r * k + b], w);
                for (size_t j = 0; j < QK; ++j) {
                    const double term = static_cast<double>(a[j]) * w[j];
                    sum += term;
                    magnitude += std::abs(term);
                }
            }
            CHECK(std::abs(sum - scalar[m * rows + r]) <= 2e-6 * magnitude + 1e-8);
        }
    }
}

template<class W>
void kernels(Backend backend) {
    boundaries<W>(backend);
    parity<W>(backend, 1, 32);
    parity<W>(backend, 3, 96);
    parity<W>(backend, 7, 224);
    parity<W>(backend, 8, 2304);
    parity<W>(backend, 9, 4096);
}

} // namespace

int main(int argc, char** argv) {
    CHECK(argc == 2);
    const std::string_view suite(argv[1]);
    if (suite == "formats") {
        half_conversion();
        patterns();
        quantizers();
        return 0;
    }
    Backend backend = Backend::Auto;
    if (suite == "scalar") backend = Backend::Scalar;
    else if (suite == "avx2") backend = Backend::AVX2;
    else if (suite == "avx-vnni") backend = Backend::AVXVNNI;
    else CHECK(suite == "auto");

    CHECK(best_backend() != Backend::Auto && backend_available(best_backend()));
    if (!backend_available(backend)) {
        std::array<BlockQ4_0, 1> w{};
        std::array<BlockQ8_0, 1> x{};
        std::array<float, 1> y{3};
        CHECK(gemv(MatrixViewQ4_0{w, 1, QK}, x, y, backend) == Status::UnsupportedBackend);
        CHECK(y[0] == 3);
        std::puts("Backend unavailable in this build or on this CPU");
        return 77;
    }
    kernels<BlockQ4_0>(backend);
    kernels<BlockQ5_0>(backend);
    return 0;
}
