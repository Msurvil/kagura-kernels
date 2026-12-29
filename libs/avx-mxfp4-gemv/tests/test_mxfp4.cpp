// SPDX-License-Identifier: MIT
#include "mxfp4.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace mxfp4;

#define CHECK(expr) do { if (!(expr)) throw std::runtime_error( \
    std::string("line ") + std::to_string(__LINE__) + " failed: " #expr); } while (false)

constexpr auto scalar = Backend::Scalar;
constexpr auto simd = Backend::AVX2;
constexpr std::array backends{scalar, simd, Backend::Auto};
constexpr std::array<float, 8> positive{0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
constexpr float inf = std::numeric_limits<float>::infinity();
using Values = std::array<float, 32>;

bool same(float a, float b) {
    return std::bit_cast<std::uint32_t>(a) == std::bit_cast<std::uint32_t>(b);
}

unsigned nibble(const BlockMXFP4& block, std::size_t i) {
    const unsigned byte = block.qs[i / 2];
    return i % 2 == 0 ? byte % 16 : byte / 16;
}

void format() {
    static_assert(sizeof(BlockMXFP4) == 17 && alignof(BlockMXFP4) == 1);
    static_assert(offsetof(BlockMXFP4, e8m0) == 0 && offsetof(BlockMXFP4, qs) == 1);
    // Place every pattern in both the high and low positions.
    BlockMXFP4 block{127, {0x10,0x32,0x54,0x76,0x98,0xba,0xdc,0xfe,
                           0xef,0xcd,0xab,0x89,0x67,0x45,0x23,0x01}};
    for (auto backend : backends) {
        if (!backend_available(backend)) continue;
        for (int e = 0; e <= 255; ++e) {
            block.e8m0 = static_cast<std::uint8_t>(e);
            Values out{};
            dequantize_mxfp4_to_fp32({&block, 1}, out, backend);
            for (std::size_t i = 0; i < 32; ++i) {
                const auto code = i < 16 ? i : 31 - i;
                const float v = positive[code % 8];
                if (e == 255) CHECK(std::isnan(out[i]));
                else CHECK(same(out[i], std::ldexp(code >= 8 ? -v : v, e - 127)));
            }
            if (e <= 252) {
                BlockMXFP4 packed{};
                quantize_fp32_to_mxfp4(out, {&packed, 1}, backend);
                CHECK(std::memcmp(&block, &packed, sizeof block) == 0);
            }
        }

        Values src{};
        src[0] = -0.f;
        BlockMXFP4 packed{};
        quantize_fp32_to_mxfp4(src, {&packed, 1}, backend);
        CHECK(packed.e8m0 == 0 && packed.qs[0] == 8);
        for (std::size_t i = 1; i < 32; ++i) CHECK(nibble(packed, i) == 0);
        src[31] = -std::numeric_limits<float>::denorm_min();
        quantize_fp32_to_mxfp4(src, {&packed, 1}, backend);
        CHECK(packed.e8m0 == 0 && nibble(packed, 31) == 8);
        src[31] = -std::numeric_limits<float>::max();
        quantize_fp32_to_mxfp4(src, {&packed, 1}, backend);
        CHECK(packed.e8m0 == 252 && nibble(packed, 31) == 15);
        for (float bad : {inf, -inf, std::numeric_limits<float>::quiet_NaN()}) {
            for (std::size_t i = 0; i < 32; ++i) {
                src.fill(4.f);
                src[i] = bad;
                quantize_fp32_to_mxfp4(src, {&packed, 1}, backend);
                CHECK(packed.e8m0 == 255);
                for (auto q : packed.qs) CHECK(q == 0);
                CHECK(std::isnan(dot_mxfp4_fp32({&packed, 1}, Values{}, backend)));
            }
        }
    }
}

// Independent reference using distances in double precision, without midpoint branches.
unsigned nearest(double value) {
    const double a = std::abs(value);
    unsigned best = 0;
    for (unsigned i = 1; i < positive.size(); ++i) {
        const double d = std::abs(a - positive[i]);
        const double prev = std::abs(a - positive[best]);
        if (d < prev || (d == prev && i % 2 == 0)) best = i;
    }
    return best + (std::signbit(value) ? 8u : 0u);
}

void check_encoding(const Values& src) {
    float peak = 0.f;
    for (float v : src) peak = std::max(peak, std::abs(v));
    const int exponent = peak == 0 ? -127 : std::max(-127, std::ilogb(peak) - 2);
    for (auto backend : backends) {
        if (!backend_available(backend)) continue;
        BlockMXFP4 block{};
        quantize_fp32_to_mxfp4(src, {&block, 1}, backend);
        CHECK(block.e8m0 == exponent + 127);
        for (std::size_t i = 0; i < src.size(); ++i)
            CHECK(nibble(block, i) == nearest(std::ldexp(static_cast<double>(src[i]), -exponent)));
    }
}

float sample(std::mt19937& gen) {
    return static_cast<float>(gen() >> 8) * 0x1p-23f - 1.f;
}

void quantization() {
    std::mt19937 gen(173);
    for (int e = -127; e <= 125; ++e) {
        for (float sign : {-1.f, 1.f}) {
            Values src{};
            src.back() = std::ldexp(6.f, e);  // Pin the shared exponent.
            for (std::size_t j = 0; j < 7; ++j) {
                const float mid = std::ldexp((positive[j] + positive[j + 1]) / 2.f, e);
                src[j * 3] = sign * std::nextafter(mid, 0.f);
                src[j * 3 + 1] = sign * mid;
                src[j * 3 + 2] = sign * std::nextafter(mid, inf);
            }
            check_encoding(src);
        }
        Values varied{};
        for (auto& v : varied) v = std::ldexp(7.99f * sample(gen), e);
        check_encoding(varied);
        varied.fill(std::ldexp(4.f, e));
        check_encoding(varied);
        varied.fill(std::nextafter(varied.front(), 0.f));
        check_encoding(varied);
    }

    std::vector<float> src(32 * 4096);
    for (auto& v : src) {
        v = 0;
        for (int j = 0; j < 6; ++j) v += sample(gen);
    }
    std::vector<BlockMXFP4> ref(src.size() / 32), packed(ref.size());
    std::vector<float> decoded(src.size()), out(src.size());
    quantize_fp32_to_mxfp4(src, ref, scalar);
    dequantize_mxfp4_to_fp32(ref, decoded, scalar);
    for (auto backend : backends) {
        if (!backend_available(backend)) continue;
        quantize_fp32_to_mxfp4(src, packed, backend);
        CHECK(std::memcmp(ref.data(), packed.data(), packed.size() * sizeof(BlockMXFP4)) == 0);
        dequantize_mxfp4_to_fp32(packed, out, backend);
        CHECK(std::memcmp(out.data(), decoded.data(), out.size() * sizeof(float)) == 0);
    }
    double power = 0, noise = 0;
    for (std::size_t i = 0; i < src.size(); ++i) {
        const double v = src[i], diff = v - decoded[i];
        power += v * v;
        noise += diff * diff;
    }
    const double snr = 10. * std::log10(power / noise);
    std::cout << "Round-trip SNR " << snr << " dB\n";
    CHECK(snr > 18.);
}

void check_gemv(std::size_t rows, std::size_t cols) {
    std::mt19937 gen(4927);
    std::vector<float> weights(rows * cols), inputs(16 * cols);
    for (auto& v : weights) v = sample(gen);
    for (auto& v : inputs) v = sample(gen);
    std::vector<BlockMXFP4> blocks(weights.size() / 32);
    quantize_fp32_to_mxfp4(weights, blocks, scalar);
    dequantize_mxfp4_to_fp32(blocks, weights, scalar);
    const MatrixViewMXFP4 view{blocks, rows, cols};
    std::vector<float> ref(16 * rows);
    gemv_mxfp4_fp32(view, inputs, ref, 16, scalar);
    for (std::size_t j = 0; j < 16; ++j) {
        const auto x = std::span(inputs).subspan(j * cols, cols);
        for (std::size_t r = 0; r < rows; ++r) {
            const auto w = view.blocks.subspan(r * (cols / 32), cols / 32);
            const float expected = ref[j * rows + r];
            double sum = 0, abs_sum = 0;
            for (std::size_t k = 0; k < cols; ++k) {
                const double term = static_cast<double>(weights[r * cols + k]) * x[k];
                sum += term;
                abs_sum += std::abs(term);
            }
            CHECK(std::abs(sum - expected) <= 1.e-5 * abs_sum);
            for (auto backend : backends)
                if (backend_available(backend)) CHECK(same(dot_mxfp4_fp32(w, x, backend), expected));
        }
    }
    for (std::size_t m = 1; m <= 16; ++m) {
        for (auto backend : backends) {
            if (!backend_available(backend)) continue;
            std::vector<float> out(rows * m, inf);
            gemv_mxfp4_fp32(view, std::span(inputs).first(m * cols), out, m, backend);
            CHECK(std::memcmp(out.data(), ref.data(), out.size() * sizeof(float)) == 0);
        }
    }
}

void check_extreme_rows() {
    constexpr std::array<std::uint8_t, 7> exponents{0, 255, 1, 127, 252, 253, 254};
    constexpr std::size_t rows = exponents.size();
    constexpr std::size_t m = 16;
    std::array<BlockMXFP4, rows> blocks{};
    for (std::size_t r = 0; r < rows; ++r) blocks[r] = {exponents[r], {2}};
    std::array<float, 32 * m> x{};
    for (std::size_t j = 0; j < m; ++j) x[j * 32] = j % 2 == 0 ? 1.f : -1.f;
    for (auto backend : backends) {
        if (!backend_available(backend)) continue;
        std::array<float, rows * m> y{};
        for (std::size_t batch : {1u, 4u, 8u, 16u}) {
            gemv_mxfp4_fp32({blocks, rows, 32}, std::span(x).first(32 * batch),
                             std::span(y).first(rows * batch), batch, backend);
            for (std::size_t j = 0; j < batch; ++j) {
                for (std::size_t r = 0; r < rows; ++r) {
                    const float v = y[j * rows + r];
                    if (exponents[r] == 255) CHECK(std::isnan(v));
                    else CHECK(same(v, std::ldexp(x[j * 32], exponents[r] - 127)));
                }
            }
        }
    }
}

void kernels() {
    // A rounded multiply followed by add would give 2^-23 instead of 2^-24.
    BlockMXFP4 w{127, {2,0,0,0,3}};
    Values x{};
    x[0] = -std::nextafter(1.5f, 2.f);
    x[8] = std::nextafter(1.f, 2.f);
    for (auto backend : backends)
        if (backend_available(backend)) CHECK(dot_mxfp4_fp32({&w, 1}, x, backend) == 0x1p-24f);
    check_extreme_rows();
    check_gemv(1, 32);
    check_gemv(7, 96);
    check_gemv(9, 288);
    check_gemv(5, 4096);
}

template<class Fn>
void rejects(Fn fn) {
    try {
        fn();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("expected std::invalid_argument");
}

void validation() {
    CHECK(backend_available(Backend::Auto) && backend_available(scalar));
    CHECK(best_backend() == (backend_available(simd) ? simd : scalar));
    std::cout << "Auto backend " << (best_backend() == simd ? "AVX2+FMA" : "Scalar") << '\n';
    if (!backend_available(simd)) rejects([] { (void)dot_mxfp4_fp32({}, {}, simd); });
    rejects([] { quantize_fp32_to_mxfp4({}, {}, static_cast<Backend>(42)); });

    quantize_fp32_to_mxfp4({}, {});
    dequantize_mxfp4_to_fp32({}, {});
    CHECK(same(dot_mxfp4_fp32({}, {}), 0.f));
    std::array<BlockMXFP4, 1> blocks{};
    Values x{};
    std::array<float, 1> y{42.f};
    gemv_mxfp4_fp32({{}, 0, 32}, x, {}, 1);
    gemv_mxfp4_fp32({{}, 1, 0}, {}, y, 1);
    CHECK(same(y[0], 0.f));

    const MatrixViewMXFP4 w{blocks, 1, 32};
    rejects([&] { quantize_fp32_to_mxfp4(std::span(x).first(31), blocks); });
    rejects([&] { quantize_fp32_to_mxfp4(x, {}); });
    rejects([&] { dequantize_mxfp4_to_fp32(blocks, y); });
    rejects([&] { (void)dot_mxfp4_fp32(blocks, {}); });
    rejects([&] { gemv_mxfp4_fp32(w, {}, {}, 0); });
    rejects([&] { gemv_mxfp4_fp32({{}, 0, 0}, {}, {}, 17); });
    rejects([&] { gemv_mxfp4_fp32(w, {}, y, 1); });
    rejects([&] { gemv_mxfp4_fp32(w, x, {}, 1); });
    rejects([&] { gemv_mxfp4_fp32({{}, 1, 32}, x, y, 1); });
    rejects([&] { gemv_mxfp4_fp32({blocks, 1, 31}, std::span(x).first(31), y, 1); });
    constexpr auto huge = std::numeric_limits<std::size_t>::max() / 2 + 1;
    rejects([&] { gemv_mxfp4_fp32({{}, huge, 64}, std::array<float, 128>{}, {}, 2); });
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const std::string_view test = argc == 2 ? argv[1] : "all";
        if (argc > 2 || (test != "format" && test != "quantization" && test != "kernels"
                         && test != "validation" && test != "all"))
            throw std::invalid_argument("unknown test group");
        if (test == "format" || test == "all") format();
        if (test == "quantization" || test == "all") quantization();
        if (test == "kernels" || test == "all") kernels();
        if (test == "validation" || test == "all") validation();
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
