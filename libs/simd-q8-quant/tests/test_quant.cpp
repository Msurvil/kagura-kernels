// SPDX-License-Identifier: MIT
#include "simd_q8/quant.h"

#include <algorithm>
#include <array>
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
using namespace simd_q8;
using Limits = std::numeric_limits<float>;

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "Check failed at line %d: %s\n", __LINE__, #expr); \
    std::exit(1); \
} } while (false)

constexpr std::array backends{Backend::Scalar, Backend::AVX2, Backend::AVX_VNNI, Backend::Auto};

std::uint16_t bf16(float f) {
    return static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(f) >> 16);
}

float expand(std::uint16_t b) {
    return std::bit_cast<float>(static_cast<std::uint32_t>(b) << 16);
}

// Independent reference rounding, in units of the target exponent's ULP.
float half_reference(float x) {
    x = std::clamp(x, -65504.0f, 65504.0f);
    int exponent = 0;
    std::frexp(x, &exponent);
    const float step = std::ldexp(1.0f, std::max(-24, exponent - 11));
    return std::nearbyint(x / step) * step;
}

float value(std::uint16_t h) {
    const int e = (h >> 10) & 31;
    CHECK(e != 31);
    const float significand = static_cast<float>((h & 1023) + (e ? 1024 : 0));
    return std::ldexp((h & 32768) ? -significand : significand, std::max(1, e) - 25);
}

float value(float f) {
    CHECK(std::isfinite(f));
    return f;
}

template<class B>
void check_reference(const float* x, const B* blocks, std::size_t n) {
    constexpr bool half = std::is_same_v<B, BlockQ8_1>;
    constexpr float limit = half ? 65504.0f * 127 : 0x1.fffffcp127f;
    constexpr float floor = half ? 0x1p-24f : Limits::denorm_min();
    for (std::size_t i = 0; i < block_count(n); ++i) {
        const auto& block = blocks[i];
        float input[block_size]{};
        float peak = 0;
        for (std::size_t j = 0; j < block_size && i * block_size + j < n; ++j) {
            const float v = x[i * block_size + j];
            input[j] = std::isnan(v) ? 0.0f : std::clamp(v, -limit, limit);
            peak = std::max(peak, std::abs(input[j]));
        }
        const float d = (peak == 0 || (half && peak <= floor / 2)) ? 0 :
                        std::max(peak / 127, floor);
        CHECK(value(block.d) == (half ? half_reference(d) : d));
        int sum = 0;
        for (std::size_t j = 0; j < block_size; ++j) {
            const bool tiny = peak < 127 * (half ? floor : Limits::min());
            const float scaled = d == 0 ? 0 : (tiny ? input[j] / d : input[j] * (127 / peak));
            const float expected = std::clamp(std::nearbyint(scaled), -127.0f, 127.0f);
            CHECK(block.qs[j] == expected);
            sum += block.qs[j];
        }
        const float s = static_cast<float>(sum) * d;
        CHECK(value(block.s) == (half ? half_reference(s) : std::clamp(s, -Limits::max(), Limits::max())));
    }
}

void layout() {
    CHECK(sizeof(BlockQ8_1) == 36 && offsetof(BlockQ8_1, qs) == 4);
    CHECK(sizeof(BlockQ8_1F32) == 40 && offsetof(BlockQ8_1F32, qs) == 8);
    CHECK(block_count(0) == 0 && block_count(32) == 1 && block_count(33) == 2);
    constexpr auto biggest = std::numeric_limits<std::size_t>::max();
    CHECK(block_count(biggest) == biggest / 32 + 1);
    CHECK(resolve_backend(Backend::Scalar) == Backend::Scalar);
    CHECK(resolve_backend() == resolve_backend(Backend::AVX_VNNI));
    CHECK(resolve_backend(Backend::AVX2) != Backend::AVX_VNNI);
    std::printf("Selected backend %d (1 scalar, 2 AVX2, 3 AVX-VNNI)\n", static_cast<int>(resolve_backend()));
    for (auto backend : backends) {
        BlockQ8_1* empty = nullptr;
        quantize_fp32_to_q8_1(nullptr, empty, 0, backend);
        quantize_bf16_to_q8_1(nullptr, empty, 0, backend);
        fused_swiglu_fp32_to_q8_1(nullptr, nullptr, empty, 0, backend);
        dequantize_q8_1_to_fp32(empty, nullptr, 0, backend);
        swiglu_fp32(nullptr, nullptr, nullptr, 0, backend);

        const float input[]{127, -127, 0.5f, 1.5f, 2.5f, -3.5f, -1};
        const std::int8_t expected[32]{127, -127, 0, 2, 2, -4, -1};
        BlockQ8_1 b;
        quantize_fp32_to_q8_1(input, &b, 7, backend);
        CHECK(b.d == 0x3c00 && b.s == 0xbc00);
        CHECK(std::memcmp(expected, b.qs, 32) == 0);

        float tiny[]{Limits::denorm_min(), -190 * Limits::denorm_min()};
        BlockQ8_1F32 f;
        quantize_fp32_to_q8_1(tiny, &f, 2, backend);
        CHECK(f.d == Limits::denorm_min() && f.qs[0] == 1 && f.qs[1] == -127);
        quantize_fp32_to_q8_1(tiny, &b, 2, backend);
        CHECK(b.d == 0 && b.s == 0 && b.qs[0] == 0 && b.qs[1] == 0);

        const float extremes[]{Limits::infinity(), Limits::max(), Limits::quiet_NaN()};
        quantize_fp32_to_q8_1(extremes, &b, 3, backend);
        CHECK(b.d == 0x7bff && b.s == 0x7bff);
        CHECK(b.qs[0] == 127 && b.qs[1] == 127 && b.qs[2] == 0);
        quantize_fp32_to_q8_1(extremes, &f, 3, backend);
        CHECK(f.s == Limits::max() && f.qs[0] == 127 && f.qs[1] == 127 && f.qs[2] == 0);
    }
}

template<class B>
void exercise(const float* src, const float* up, std::size_t n) {
    // Misalign by one element and leave no surplus capacity at the end for ASan.
    std::vector<std::uint16_t> words(n + 1);
    std::vector<float> expanded(n), product(n), decoded(n);
    for (std::size_t i = 0; i < n; ++i) {
        words[i + 1] = bf16(src[i]);
        expanded[i] = expand(words[i + 1]);
    }
    const auto count = block_count(n);
    std::vector<B> reference(count), reduced(count), combined(count), output(count + 1);
    B* out = output.data() + 1;
    quantize_fp32_to_q8_1(src, reference.data(), n, Backend::Scalar);
    quantize_fp32_to_q8_1(expanded.data(), reduced.data(), n, Backend::Scalar);
    swiglu_fp32(src, up, product.data(), n, Backend::Scalar);
    quantize_fp32_to_q8_1(product.data(), combined.data(), n, Backend::Scalar);
    check_reference(src, reference.data(), n);
    check_reference(expanded.data(), reduced.data(), n);
    check_reference(product.data(), combined.data(), n);

    for (auto b : backends) {
        quantize_fp32_to_q8_1(src, out, n, b);
        CHECK(std::memcmp(out, reference.data(), count * sizeof(B)) == 0);
        dequantize_q8_1_to_fp32(out, decoded.data(), n, b);
        for (std::size_t i = 0; i < n; ++i) {
            const B& block = reference[i / block_size];
            CHECK(std::isfinite(decoded[i]));
            CHECK(decoded[i] == value(block.d) * static_cast<float>(block.qs[i % block_size]));
        }
        quantize_bf16_to_q8_1(words.data() + 1, out, n, b);
        CHECK(std::memcmp(out, reduced.data(), count * sizeof(B)) == 0);
        fused_swiglu_fp32_to_q8_1(src, up, out, n, b);
        CHECK(std::memcmp(out, combined.data(), count * sizeof(B)) == 0);
        swiglu_fp32(src, up, decoded.data(), n, b);
        CHECK(std::equal(decoded.begin(), decoded.end(), product.begin()));
    }
}

void quantization() {
    // Exercise every BF16 encoding, including signaling NaNs and both zeros.
    std::vector<float> encodings(65536), ones(65536, 1.0f);
    for (std::size_t i = 0; i < encodings.size(); ++i)
        encodings[i] = expand(static_cast<std::uint16_t>(i));
    exercise<BlockQ8_1>(encodings.data(), ones.data(), encodings.size());
    exercise<BlockQ8_1F32>(encodings.data(), ones.data(), encodings.size());

    std::mt19937 random(13579);
    std::normal_distribution<float> normal;
    constexpr std::array scales{0.0f, Limits::denorm_min(), Limits::min(), 0x1p-25f,
        0x1p-24f, 0x1p-19f, 0x1p-14f, 0.1f, 1.0f, 15.5f, 30000.0f, 1e7f, 1e32f, Limits::max()};
    for (std::size_t tail = 0; tail < block_size; ++tail) {
        const auto n = (tail == 0 ? 128 : 32) * block_size + tail;
        std::vector<float> x(n + 1), y(n + 1);
        for (std::size_t i = 0; i < n; ++i) {
            const std::size_t block = i / block_size;
            const float scale = scales[block % scales.size()];
            const auto bits = static_cast<std::uint32_t>(random());
            x[i + 1] = block < scales.size() ? (i % 2 ? scale : -scale) :
                       block % 5 == 0 ? std::bit_cast<float>(bits) : normal(random) * scale;
            y[i + 1] = normal(random);
        }
        x[1] = -0.0f;
        x[33] = Limits::quiet_NaN();
        x[34] = -Limits::infinity();
        x[35] = Limits::infinity();
        y[35] = 0;
        y[43] = Limits::quiet_NaN();
        y[65] = Limits::infinity();
        exercise<BlockQ8_1>(x.data() + 1, y.data() + 1, n);
        exercise<BlockQ8_1F32>(x.data() + 1, y.data() + 1, n);
        if (tail) exercise<BlockQ8_1>(x.data() + 1, y.data() + 1, tail);
    }
}

double silu_reference(double x) {
    return x < -110 ? -0.0 : x / (1.0 + std::exp(-x));
}

void activation() {
    const float special[]{Limits::quiet_NaN(), -Limits::infinity(), Limits::infinity(),
                          Limits::infinity(), -1, 1, 0, 0};
    const float factors[]{1, 1, -1, 0, Limits::infinity(), Limits::infinity(), 0, 0};
    for (auto backend : backends) {
        float y[8];
        swiglu_fp32(special, factors, y, 8, backend);
        CHECK(y[0] == 0 && y[1] == 0 && y[2] == -Limits::max() && y[3] == 0);
        CHECK(y[4] == -Limits::max() && y[5] == Limits::max());
    }
    std::vector<float> gate{-Limits::max(), -110, -87, -0.0f, 0.0f, 18, Limits::max(),
                            Limits::min(), -Limits::min(), Limits::denorm_min()};
    for (int i = -115 * 4096; i <= 32 * 4096; ++i)
        gate.push_back(static_cast<float>(i) / 4096);
    std::vector<float> up(gate.size(), 1), result(gate.size()), scalar(gate.size());
    swiglu_fp32(gate.data(), up.data(), scalar.data(), gate.size(), Backend::Scalar);
    double max_relative = 0;
    for (auto backend : backends) {
        swiglu_fp32(gate.data(), up.data(), result.data(), gate.size(), backend);
        CHECK(result == scalar);
        for (std::size_t i = 0; i < gate.size(); ++i) {
            const double exact = silu_reference(gate[i]);
            const double error = std::abs(result[i] - exact);
            CHECK(std::isfinite(result[i]));
            if (std::abs(exact) >= Limits::min())
                max_relative = std::max(max_relative, error / std::abs(exact));
            else
                CHECK(error <= Limits::denorm_min());
        }
    }
    std::printf("SiLU sweep %zu samples, maximum normal relative error %.6g\n",
                gate.size(), max_relative);
    CHECK(max_relative < 1e-5);
}

template<class B>
void accuracy() {
    constexpr std::size_t n = 65539;
    std::mt19937 random(2468);
    std::normal_distribution<float> normal;
    std::vector<float> src(n), up(n), decoded(n);
    std::vector<std::uint16_t> words(n);
    std::vector<B> packed(block_count(n));
    for (std::size_t i = 0; i < n; ++i) {
        src[i] = normal(random);
        words[i] = bf16(src[i]);
        up[i] = normal(random);
    }
    for (int kind : {0, 1, 2}) {
        if (kind == 0) quantize_fp32_to_q8_1(src.data(), packed.data(), n);
        if (kind == 1) quantize_bf16_to_q8_1(words.data(), packed.data(), n);
        if (kind == 2) fused_swiglu_fp32_to_q8_1(src.data(), up.data(), packed.data(), n);
        dequantize_q8_1_to_fp32(packed.data(), decoded.data(), n);
        double energy = 0, noise = 0, worst = 0;
        for (std::size_t i = 0; i < n; ++i) {
            const double x = kind == 0 ? src[i] : kind == 1 ? expand(words[i]) :
                             silu_reference(src[i]) * up[i];
            const double error = std::abs(x - decoded[i]);
            energy += x * x;
            noise += error * error;
            worst = std::max(worst, error);
            CHECK(error <= (std::is_same_v<B, BlockQ8_1> ? 0.566 : 0.501) *
                           value(packed[i / block_size].d));
        }
        const double snr = 10 * std::log10(energy / noise);
        std::printf("%zu-byte blocks, %s, SNR %.2f dB, max abs error %.6g\n",
                    sizeof(B), kind == 0 ? "FP32" : kind == 1 ? "BF16" : "SwiGLU", snr, worst);
        CHECK(snr > 40);
    }
}

}  // namespace

int main(int argc, char** argv) {
    CHECK(argc == 2);
    const std::string_view name(argv[1]);
    if (name == "layout") layout();
    else if (name == "quantization") quantization();
    else if (name == "activation") activation();
    else if (name == "accuracy") {
        accuracy<BlockQ8_1>();
        accuracy<BlockQ8_1F32>();
    } else return 1;
}
