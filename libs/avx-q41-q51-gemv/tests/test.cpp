// SPDX-License-Identifier: MIT
#include "avx_q41_q51_gemv.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <string_view>
#include <type_traits>
#include <vector>

namespace {
using namespace qgemv;
static_assert(QK == 32 && sizeof(BlockQ4_1) == 20 && sizeof(BlockQ5_1) == 24);
static_assert(std::is_trivially_copyable_v<BlockQ4_1> && std::is_trivially_copyable_v<BlockQ5_1>);
static_assert(offsetof(BlockQ4_1, d) == 0 && offsetof(BlockQ5_1, d) == 0);

#define CHECK(test) do { if (!(test)) { \
    std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #test); \
    std::exit(EXIT_FAILURE); \
} } while (false)

struct Random {
    std::uint32_t state = 1729;
    float operator()() {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return static_cast<float>(state >> 8) * 0x1p-23f - 1.0f;
    }
};

template<class Block>
bool quantize(const float* input, Block* dst, std::size_t count) {
    if constexpr (std::is_same_v<Block, BlockQ4_1>) return quantize_q4_1(input, dst, count);
    else if constexpr (std::is_same_v<Block, BlockQ5_1>) return quantize_q5_1(input, dst, count);
    else return quantize_q8_1(input, dst, count);
}

void test_half() {
    CHECK(float_to_half(0.0f) == 0 && float_to_half(-0.0f) == 0x8000);
    CHECK(float_to_half(1.0f) == 0x3c00 && float_to_half(-2.0f) == 0xc000);
    CHECK(float_to_half(0x1p-25f) == 0 && float_to_half(0x1.8p-24f) == 2);
    CHECK(float_to_half(0x1.002p0f) == 0x3c00 && float_to_half(0x1.006p0f) == 0x3c02);
    CHECK(half_to_float(1) == 0x1p-24f && half_to_float(0x0400) == 0x1p-14f);
    CHECK(half_to_float(0x7bff) == 65504.0f && float_to_half(65520.0f) == 0x7c00);
    CHECK(std::isinf(half_to_float(0xfc00)));
    for (unsigned i = 0; i < 65536; ++i) {
        const auto h = static_cast<std::uint16_t>(i);
        const float f = half_to_float(h);
        if ((i & 0x7fffu) > 0x7c00u) CHECK(std::isnan(f));
        else CHECK(float_to_half(f) == h);
    }
}

void test_layout() {
    // External-format fixture with independently specified nibbles and high bits.
    BlockQ4_1 four{0x3800, 0xc000, {}};
    BlockQ5_1 five{0x3800, 0xc000, {0x81, 0x42, 0x24, 0x18}, {}};
    for (int i = 0; i < 16; ++i) {
        four.qs[i] = five.qs[i] = static_cast<std::uint8_t>(i + 16 * (15 - i));
    }
    float ref4[QK], ref5[QK];
    CHECK(dequantize(&four, ref4) && dequantize(&five, ref5));
    for (int i = 0; i < 32; ++i) {
        const float low = 0.5f * static_cast<float>(i < 16 ? i : 31 - i) - 2.0f;
        CHECK(ref4[i] == low);
        const bool high = i == 0 || i == 7 || i == 9 || i == 14 ||
                          i == 18 || i == 21 || i == 27 || i == 28;
        CHECK(ref5[i] == low + (high ? 8.0f : 0.0f));
    }

    // Codes 0..31 with d=1 and m=-5. Interleave the high bits within every byte.
    for (int i = 0; i < 32; ++i) {
        ref5[i] = static_cast<float>((13 * i) % 32 - 5);
        ref4[i] = static_cast<float>((i < 16 ? i : 31 - i) - 5);
    }
    CHECK(quantize_q4_1(ref4, &four) && quantize_q5_1(ref5, &five));
    CHECK(five.d == 0x3c00 && five.m == 0xc500 && four.d == five.d && four.m == five.m);
    unsigned bitmap = 0;
    for (unsigned i = 0; i < 32; ++i) {
        const unsigned q = (13 * i) % 32;
        bitmap |= (q >> 4) << i;
        if (i < 16) {
            CHECK(four.qs[i] == i + 16 * (15 - i));
            CHECK(five.qs[i] == (q & 15u) * 17);
        }
    }
    for (unsigned i = 0; i < 4; ++i) CHECK(five.qh[i] == ((bitmap >> (8 * i)) & 255u));
}

template<class Block>
void test_snr(const char* name, double minimum_db) {
    constexpr std::size_t count = 512 * QK;
    std::vector<float> input(count), output(count);
    std::vector<Block> packed(count / QK);
    std::generate(input.begin(), input.end(), Random{});
    CHECK(quantize(input.data(), packed.data(), count));
    CHECK(dequantize(packed.data(), output.data(), count));
    double power = 0;
    double noise = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const double delta = static_cast<double>(input[i]) - output[i];
        power += static_cast<double>(input[i]) * input[i];
        noise += delta * delta;
    }
    const double snr = 10.0 * std::log10(power / noise);
    std::printf("%s round-trip SNR %.2f dB\n", name, snr);
    CHECK(snr > minimum_db && std::isfinite(snr));
}

void test_dispatch() {
    const auto best = best_backend();
    CHECK(is_supported(Backend::Auto) && is_supported(Backend::Scalar));
    CHECK(best == (is_supported(Backend::AVX_VNNI) ? Backend::AVX_VNNI :
                   is_supported(Backend::AVX2) ? Backend::AVX2 : Backend::Scalar));
    if (best == Backend::AVX_VNNI) CHECK(is_supported(Backend::AVX2));
    BlockQ4_1 w{};
    BlockQ8_1 x{};
    float y = 17;
    float zeros[QK]{};
    CHECK(!gemm(&w, &x, &y, 1, 32, 0));
    CHECK(!gemm(&w, &x, &y, 1, 32, 17));
    CHECK(!gemm(&w, &x, &y, 0, 32));
    CHECK(!gemm(&w, &x, &y, 1, 0));
    CHECK(!gemm(&w, &x, &y, 1, 33));
    CHECK(!gemm(&w, nullptr, &y, 1, 32));
    CHECK(!gemm(&w, &x, nullptr, 1, 32));
    CHECK(!gemm(static_cast<BlockQ4_1*>(nullptr), &x, &y, 1, 32));
    constexpr auto max = std::numeric_limits<std::size_t>::max();
    CHECK(!gemm(&w, &x, &y, max, 32));
    CHECK(!gemm(&w, &x, &y, 1, max - 31));
    CHECK(!dequantize(&w, &y, 1) && !dequantize(&x, &y, 0));
    CHECK(!quantize_q4_1(zeros, &w, 31) && !quantize_q5_1(zeros, nullptr));
    CHECK(!quantize_q8_1(nullptr, &x) && !quantize_q8_1(zeros, &x, 17));
    x.s = 31;
    for (auto target : {Backend::AVX2, Backend::AVX_VNNI, static_cast<Backend>(99)}) {
        if (is_supported(target)) continue;
        CHECK(!gemm(&w, &x, &y, 1, QK, 1, target));
        CHECK(!quantize_q8_1(zeros, &x, QK, target));
    }
    CHECK(y == 17 && x.s == 31);
    std::printf("Automatic dispatch selected %s\n", backend_name(best));
}

void test_activations(Backend backend) {
    constexpr std::size_t count = 257 * QK;
    std::vector<float> samples(count + 1);
    float* input = samples.data() + 1;
    std::generate_n(input, count, Random{});
    std::fill_n(input, QK, 0.0f);
    std::fill_n(input + QK, QK, -0.75f);
    std::fill_n(input + 2 * QK, QK, 0x1p-124f);
    input[3 * QK] = 127;
    input[3 * QK + 1] = -1.5f;
    input[3 * QK + 2] = 2.5f;
    input[3 * QK + 3] = 3.5f;
    std::vector<BlockQ8_1> ref(count / QK), got(count / QK + 1);
    CHECK(quantize_q8_1(input, ref.data(), count, Backend::Scalar));
    CHECK(quantize_q8_1(input, got.data() + 1, count, backend));
    CHECK(std::memcmp(got.data() + 1, ref.data(), ref.size() * sizeof(BlockQ8_1)) == 0);
    CHECK(ref[0].d == 0 && ref[0].s == 0);
    CHECK(ref[1].qs[0] == -127 && ref[1].s == -24);
    CHECK(ref[2].qs[0] == 127);
    CHECK(ref[3].qs[1] == -2 && ref[3].qs[2] == 2 && ref[3].qs[3] == 4);
    for (const auto& a : ref) {
        const int sum = std::accumulate(a.qs, a.qs + QK, 0);
        CHECK(a.s == a.d * static_cast<float>(sum));
        for (auto q : a.qs) CHECK(q >= -127 && (a.d != 0 || q == 0));
    }
}

template<class Weight>
void test_correction(Backend backend) {
    constexpr std::size_t n = 7, m = 5;
    Weight weights[n]{};
    BlockQ8_1 x[m]{};
    float y[m * n];
    float input[QK];
    for (std::size_t j = 0; j < n; ++j) {
        std::fill_n(input, QK, static_cast<float>(j) - 3);
        CHECK(quantize(input, weights + j, QK));
        CHECK(weights[j].d == 0);
    }
    for (std::size_t i = 0; i < m; ++i) {
        std::fill_n(input, QK, static_cast<float>(i) - 2);
        CHECK(quantize_q8_1(input, x + i, QK, backend));
    }
    CHECK(gemm(weights, x, y, n, QK, m, backend));
    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            CHECK(y[i * n + j] == 32 * (static_cast<float>(i) - 2) * (static_cast<float>(j) - 3));
        }
    }
    // An externally supplied sum must be consumed as-is, even with all codes zero.
    x[0] = {};
    x[0].s = -7;
    CHECK(gemv(weights, x, y, n, QK, backend));
    CHECK(y[0] == 21 && y[6] == -21);

    // Check both zero operands against nonconstant blocks.
    for (int i = 0; i < 32; ++i) input[i] = static_cast<float>(i - 17);
    for (auto& w : weights) CHECK(quantize(input, &w, QK));
    for (auto& a : x) a = {};
    CHECK(gemm(weights, x, y, n, QK, m, backend));
    for (float value : y) CHECK(value == 0);
    for (auto& a : x) CHECK(quantize_q8_1(input, &a, QK, backend));
    for (auto& w : weights) w = {};
    CHECK(gemm(weights, x, y, n, QK, m, backend));
    for (float value : y) CHECK(value == 0);
}

template<class Weight>
void test_codes(Backend backend) {
    constexpr std::size_t n = 7;
    Weight w[n]{};
    BlockQ8_1 x[4]{};
    float y[4 * n]{};
    for (auto& v : w) {
        v.d = 0x3c00;
        for (int i = 0; i < 16; ++i) v.qs[i] = static_cast<std::uint8_t>(i * 17);
        if constexpr (std::is_same_v<Weight, BlockQ5_1>) {
            v.qh[0] = 0x53; v.qh[1] = 0x2a; v.qh[2] = 0xcf; v.qh[3] = 0x91;
        }
    }
    for (int i = 0; i < 32; ++i) {
        for (auto& a : x) {
            a = {};
            a.d = 1;
            a.qs[i] = -128;
            a.s = -128;
        }
        const int q = (i & 15) + (sizeof(Weight) == 24 && ((0x91cf2a53u >> i) & 1u) ? 16 : 0);
        CHECK(gemm(w, x, y, n, QK, 4, backend));
        for (float value : y) CHECK(value == static_cast<float>(-128 * q));
        CHECK(gemv(w, x, y, n, QK, backend));
        for (std::size_t j = 0; j < n; ++j) CHECK(y[j] == static_cast<float>(-128 * q));
    }
}

template<class Weight>
void test_matrix(Backend backend, std::size_t n, std::size_t k, float shift) {
    Random random;
    std::vector<float> w(n * k), x(max_batch * k);
    for (std::size_t i = 0; i < w.size(); ++i) {
        const float sign = (i / k) % 2 ? -1.0f : 1.0f;
        w[i] = sign * shift + random() * (0.25f + std::abs(random()));
    }
    for (std::size_t i = 0; i < x.size(); ++i) {
        x[i] = random() + (i / k % 3 == 0 ? -0.5f : 0.125f);
    }
    if (k >= 3 * QK) {
        std::fill_n(w.data() + QK, QK, 0);
        std::fill_n(x.data() + 2 * QK, QK, 0);
    }
    std::vector<Weight> weights(w.size() / QK + 1);
    std::vector<BlockQ8_1> activations(x.size() / QK + 1);
    auto* v = weights.data() + 1;
    auto* a = activations.data() + 1;
    CHECK(quantize(w.data(), v, w.size()));
    CHECK(quantize_q8_1(x.data(), a, x.size(), backend));
    CHECK(dequantize(v, w.data(), w.size()));
    CHECK(dequantize(a, x.data(), x.size()));
    std::vector<float> scalar(n * max_batch);
    CHECK(gemm(v, a, scalar.data(), n, k, max_batch, Backend::Scalar));
    // Independent FP32 dequantization oracle, with double accumulation and
    // an absolute-product error bound that remains useful under cancellation.
    for (std::size_t i = 0; i < max_batch; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            double ref = 0, magnitude = 0;
            for (std::size_t t = 0; t < k; ++t) {
                const double product = static_cast<double>(x[i * k + t]) * w[j * k + t];
                ref += product;
                magnitude += std::abs(product);
            }
            CHECK(std::abs(ref - scalar[i * n + j]) <= 2e-5 + 3e-6 * magnitude);
        }
    }
    for (std::size_t m = 1; m <= max_batch; ++m) {
        constexpr float sentinel = 1234567;
        std::vector<float> result(m * n + 2, sentinel);
        CHECK(gemm(v, a, result.data() + 1, n, k, m, backend));
        CHECK(result.front() == sentinel && result.back() == sentinel);
        for (std::size_t i = 0; i < m * n; ++i) {
            if (result[i + 1] != scalar[i]) {
                std::fprintf(stderr, "%s N=%zu K=%zu M=%zu i=%zu: got %.9g expected %.9g\n",
                             backend_name(backend), n, k, m, i, result[i + 1], scalar[i]);
                CHECK(false);
            }
        }
    }
}

template<class Weight>
void test_backend(Backend backend) {
    test_correction<Weight>(backend);
    test_codes<Weight>(backend);
    test_matrix<Weight>(backend, 1, 32, 0);
    test_matrix<Weight>(backend, 7, 96, 64);
    test_matrix<Weight>(backend, 9, 224, 0);
    test_matrix<Weight>(backend, 35, 320, -16);
    test_matrix<Weight>(backend, 8, 2304, 256);
    test_matrix<Weight>(backend, 5, 4096, 0);
}

}  // namespace

int main(int argc, char** argv) {
    CHECK(argc == 2);
    const std::string_view suite = argv[1];
    if (suite == "blocks") {
        test_half();
        test_layout();
        test_snr<BlockQ4_1>("Q4_1", 22);
        test_snr<BlockQ5_1>("Q5_1", 28);
        test_snr<BlockQ8_1>("Q8_1", 44);
        return 0;
    }
    Backend backend = Backend::Auto;
    if (suite == "dispatch") test_dispatch();
    else if (suite == "scalar") backend = Backend::Scalar;
    else if (suite == "avx2") backend = Backend::AVX2;
    else if (suite == "avx-vnni") backend = Backend::AVX_VNNI;
    else return EXIT_FAILURE;
    if (!is_supported(backend)) {
        std::printf("%s unavailable in this build or on this CPU/OS\n", backend_name(backend));
        return 77;
    }
    test_activations(backend);
    test_backend<BlockQ4_1>(backend);
    test_backend<BlockQ5_1>(backend);
    std::printf("%s passed for both formats, M=1..16\n", backend_name(backend));
}
