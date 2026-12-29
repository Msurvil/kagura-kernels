// SPDX-License-Identifier: MIT
#include "avx_q8k_gemv.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string_view>

#if defined(Q8K_TEST_MODEL)
bool check_vnni_model(const q8k::BlockQ8K* weights, const q8k::BlockQ8K* inputs);
#endif

namespace {
using namespace q8k;

static_assert(sizeof(BlockQ8K) == 292 && QK_K == 256);

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "line %d failed: %s\n", __LINE__, #expr); std::exit(1); \
} } while (false)

bool same(float x, float y) {
    return std::bit_cast<std::uint32_t>(x) == std::bit_cast<std::uint32_t>(y);
}

std::uint32_t random_bits() {
    static std::uint32_t state = 0x9e3779b9;
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

float sample() {
    return static_cast<float>(static_cast<int>(random_bits() >> 8) - 8388608) / 8388608.f;
}

int sub_sum(const BlockQ8K& b, int group) {
    int sum = 0;
    for (int i = 0; i < 16; ++i) sum += b.qs[16 * group + i];
    return sum;
}

void check_quantizer(Backend backend) {
    constexpr std::size_t count = 64;
    std::array<float, count * QK_K + 1> data{}, recovered{};
    float* src = data.data() + 1;
    float* dst = recovered.data() + 1;
    for (std::size_t k = 1; k < count; ++k) {
        const float gain = std::ldexp(1.f, static_cast<int>(k % 25) - 12);
        for (std::size_t j = 0; j < QK_K; ++j)
            src[k * QK_K + j] = gain * sample();
    }

    std::array<BlockQ8K, count> ref{}, actual;
    std::memset(actual.data(), 0x55, sizeof(actual));
    quantize_q8k(src, ref.data(), count, Backend::Scalar);
    quantize_q8k(src, actual.data(), count, backend);
    CHECK(std::memcmp(ref.data(), actual.data(), sizeof(ref)) == 0);
    dequantize_q8k(actual.data(), dst, count);
    double signal = 0, noise = 0;
    for (std::size_t k = 0; k < count; ++k) {
        const auto& b = actual[k];
        for (int g = 0; g < 16; ++g) CHECK(b.bsums[g] == sub_sum(b, g));
        float peak = 0;
        for (std::size_t j = 0; j < QK_K; ++j) {
            const auto index = k * QK_K + j;
            peak = std::max(peak, std::abs(src[index]));
            CHECK(same(dst[index], b.d * static_cast<float>(b.qs[j])));
            CHECK(b.qs[j] >= -127);
            if (!k) CHECK(b.qs[j] == 0);
            const double x = src[index];
            const double err = x - dst[index];
            signal += x * x;
            noise += err * err;
        }
        CHECK(same(b.d, peak / 127.f));
    }
    const double sqnr = 10 * std::log10(signal / noise);
    std::printf("Round-trip SQNR %.3f dB\n", sqnr);
    CHECK(sqnr > 46.0);

    using Limits = std::numeric_limits<float>;
    for (float peak : {Limits::max(), Limits::min(), Limits::denorm_min(), 127.f}) {
        std::fill_n(src, QK_K, 0.f);
        src[0] = peak;
        src[255] = -peak;
        if (peak == 127.f) {
            src[1] = 0.5f;
            src[2] = -1.5f;
            src[3] = 2.5f;
        }
        quantize_q8k(src, ref.data(), 1, Backend::Scalar);
        quantize_q8k(src, actual.data(), 1, backend);
        CHECK(std::memcmp(ref.data(), actual.data(), sizeof(BlockQ8K)) == 0);
        const auto& b = actual[0];
        CHECK(b.d > 0 && b.qs[0] > 0 && b.qs[0] == -b.qs[255]);
        if (peak == 127.f) CHECK(b.qs[1] == 0 && b.qs[2] == -2 && b.qs[3] == 2);
        dequantize_q8k(&b, dst, 1);
        CHECK(std::isfinite(dst[0]) && dst[0] > 0);
        for (int g = 0; g < 16; ++g) CHECK(b.bsums[g] == sub_sum(b, g));
    }
    src[0] = Limits::infinity();
    src[1] = -Limits::infinity();
    src[2] = Limits::quiet_NaN();
    quantize_q8k(src, actual.data(), 1, backend);
    CHECK(actual[0].d == 1.f && actual[0].qs[255] == -127);
    for (int i = 0; i < 3; ++i) CHECK(actual[0].qs[i] == 0);
    for (int g = 0; g < 16; ++g) CHECK(actual[0].bsums[g] == sub_sum(actual[0], g));
}

// Full signed-byte range, including scales and values the local encoder never emits.
BlockQ8K block(int fixed = 256) {
    BlockQ8K b{};
    b.d = sample() * 0.013f;
    for (auto& q : b.qs) {
        const int v = fixed == 256 ? static_cast<int>(random_bits() & 255u) - 128 : fixed;
        q = static_cast<std::int8_t>(v);
    }
    for (int g = 0; g < 16; ++g) b.bsums[g] = static_cast<std::int16_t>(sub_sum(b, g));
    return b;
}

int oracle(const BlockQ8K& a, const BlockQ8K& b) {
    int result = 0;
    for (std::size_t j = 0; j < QK_K; ++j) result += int(a.qs[j]) * int(b.qs[j]);
    return result;
}

void check_dots(Backend backend) {
    for (int a : {-128, -127, -1, 0, 1, 127}) {
        for (int b : {-128, -127, -1, 0, 1, 127}) {
            const auto w = block(a), x = block(b);
            CHECK(dot_q8k_q8k_integer(w, x, backend) == 256 * a * b);
            CHECK(same(dot_q8k_q8k(&w, &x, 1, backend), float(256 * a * b) * (w.d * x.d) + 0.f));
        }
    }
    CHECK(same(dot_q8k_q8k(nullptr, nullptr, 0, backend), 0.f));
    std::array<BlockQ8K, 73> w{}, x{};
    float sum = 0;
    for (std::size_t i = 0; i < w.size(); ++i) {
        w[i] = block();
        x[i] = block();
        const auto exact = oracle(w[i], x[i]);
        CHECK(dot_q8k_q8k_integer(w[i], x[i], backend) == exact);
        CHECK(dot_q8k_q8k_integer(x[i], w[i], backend) == exact);
        sum += static_cast<float>(exact) * (w[i].d * x[i].d);
        CHECK(same(dot_q8k_q8k(w.data(), x.data(), i + 1, backend), sum));
    }
}

void check_gemm(Backend backend) {
    constexpr std::size_t max_n = 11, max_m = 16, max_stride = 18;
    std::array<BlockQ8K, max_n * max_stride> weights;
    std::array<BlockQ8K, max_m * max_stride> inputs;
    for (auto& w : weights) w = block();
    for (auto& x : inputs) x = block();
    weights[0] = inputs[0] = block(-128);
    weights[1] = block(127);
    inputs[1] = {};
    for (std::size_t blocks : {1u, 3u, 9u, 16u}) {
        const std::size_t cols = blocks * QK_K;
        for (std::size_t n : {1u, 3u, 4u, 5u, 6u, 8u, 11u}) {
            const bool padded = n % 2 != 0;
            const MatrixViewQ8K w{weights.data(), n, cols, padded ? blocks + 2 : 0};
            const std::size_t pitch = padded ? n + 3 : n;
            for (std::size_t m = 1; m <= max_m; ++m) {
                const MatrixViewQ8K x{inputs.data(), m, cols, padded ? blocks + 1 : 0};
                std::array<float, (max_n + 3) * max_m + 2> actual, expected;
                actual.fill(-123456.f);
                expected = actual;
                for (std::size_t i = 0; i < m; ++i) {
                    for (std::size_t j = 0; j < n; ++j) {
                        const float ref = dot_q8k_q8k(w.row(j), x.row(i), blocks, Backend::Scalar);
                        CHECK(same(dot_q8k_q8k(w.row(j), x.row(i), blocks, backend), ref));
                        expected[1 + i * pitch + j] = ref;
                    }
                }
                CHECK(gemm_q8k_f32(w, x, actual.data() + 1, padded ? pitch : 0, backend));
                CHECK(std::memcmp(actual.data(), expected.data(), sizeof(actual)) == 0);
            }
        }
    }
}

void check_validation(Backend backend) {
    const BlockQ8K b[4]{};
    const MatrixViewQ8K w{b, 2, 512}, x{b, 1, 512};
    float out[2]{11, 22};
    const auto huge = std::numeric_limits<std::size_t>::max();
    for (auto invalid : {MatrixViewQ8K{nullptr, 1, 512}, MatrixViewQ8K{b, 0, 512},
                         MatrixViewQ8K{b, 1, 0}, MatrixViewQ8K{b, 1, 255},
                         MatrixViewQ8K{b, 1, 512, 1}, MatrixViewQ8K{b, 2, 512, huge}}) {
        CHECK(!gemm_q8k_f32(invalid, invalid, out, 0, backend));
    }
    CHECK(!gemm_q8k_f32(w, {b, 17, 512}, out, 0, backend));
    CHECK(!gemm_q8k_f32(w, {b, 1, 256}, out, 0, backend));
    CHECK(!gemm_q8k_f32(w, x, out, 1, backend));
    CHECK(!gemm_q8k_f32(w, w, out, huge, backend));
    CHECK(!gemm_q8k_f32(w, x, nullptr, 0, backend));
    CHECK(out[0] == 11 && out[1] == 22);
    CHECK(gemm_q8k_f32(w, x, out, 0, backend));
    CHECK(out[0] == 0 && out[1] == 0);
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 2) return 1;
    const std::string_view name(argv[1]);
#if defined(Q8K_TEST_MODEL)
    if (name == "vnni_model") {
        if (!is_supported(Backend::AVX2)) return 77;
        std::array<BlockQ8K, 256> weights, inputs;
        for (std::size_t i = 0; i < weights.size(); ++i) {
            const int value = i < 16 ? (i % 2 ? 127 : -128) : 256;
            weights[i] = block(value);
            inputs[i] = block(value);
        }
        CHECK(check_vnni_model(weights.data(), inputs.data()));
        return 0;
    }
#endif
    Backend backend;
    if (name == "auto") backend = Backend::Auto;
    else if (name == "scalar") backend = Backend::Scalar;
    else if (name == "avx2") backend = Backend::AVX2;
    else if (name == "vnni") backend = Backend::AVXVNNI;
    else return 1;
    CHECK(is_supported(best_backend()));
    if (!is_supported(backend)) {
        std::printf("%s unavailable\n", argv[1]);
        return 77;
    }
    check_quantizer(backend);
    check_dots(backend);
    check_gemm(backend);
    check_validation(backend);
    if (backend == Backend::Auto) {
        for (auto b : {Backend::AVX2, Backend::AVXVNNI})
            if (!is_supported(b)) check_dots(b); // Explicit unsupported requests fall back.
    }
}
