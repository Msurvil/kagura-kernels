// SPDX-License-Identifier: MIT
#include "kv_int4.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string_view>

namespace {
using namespace kv_int4;

static_assert(sizeof(BlockKVQ4Asym) == 20 && sizeof(BlockKVQ4Sym) == 18);
static_assert(offsetof(BlockKVQ4Asym, scale) == 0 && offsetof(BlockKVQ4Asym, zero_min) == 2);
static_assert(offsetof(BlockKVQ4Asym, qs) == 4);
static_assert(offsetof(BlockKVQ4Sym, scale) == 0 && offsetof(BlockKVQ4Sym, qs) == 2);
static_assert(group_size == 32);

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "Line %d failed: %s\n", __LINE__, #expr); \
    std::exit(EXIT_FAILURE); \
} } while (false)

struct Asym {
    using Block = BlockKVQ4Asym;
    static constexpr auto pack = pack_fp32_to_kv_q4_asym;
    static constexpr auto unpack = unpack_kv_q4_asym_to_fp32;
    static constexpr auto dot = dot_fp32_kv_q4_asym;
};

struct Sym {
    using Block = BlockKVQ4Sym;
    static constexpr auto pack = pack_fp32_to_kv_q4_sym;
    static constexpr auto unpack = unpack_kv_q4_sym_to_fp32;
    static constexpr auto dot = dot_fp32_kv_q4_sym;
};

constexpr Backend backends[]{Backend::Scalar, Backend::AVX2, Backend::Auto};

// Independent arithmetic reference for finite binary16 metadata.
float half(std::uint16_t bits) {
    const int exp = (bits >> 10) & 31;
    CHECK(exp != 31);
    const int mantissa = (bits & 1023) + (exp == 0 ? 0 : 1024);
    return std::ldexp(static_cast<float>((bits & 0x8000) ? -mantissa : mantissa),
                      std::max(exp, 1) - 25);
}

template<class Block>
float reference(const Block& block, std::size_t i) {
    const int q = (block.qs[i / 2] >> (4 * (i % 2))) & 15;
    if constexpr (std::is_same_v<Block, BlockKVQ4Asym>) {
        return static_cast<float>(q) * half(block.scale) + half(block.zero_min);
    } else {
        return static_cast<float>(q - 8) * half(block.scale);
    }
}

void layout() {
    std::array<float, 32> x{}, y{};
    BlockKVQ4Asym a{};
    BlockKVQ4Sym s{};
    for (auto backend : backends) {
        for (std::size_t i = 0; i < x.size(); ++i) x[i] = static_cast<float>(i % 16) - 8;
        pack_fp32_to_kv_q4_asym(x.data(), &a, x.size(), backend);
        pack_fp32_to_kv_q4_sym(x.data(), &s, x.size(), backend);
        CHECK(a.scale == 0x3c00 && a.zero_min == 0xc800 && s.scale == 0x3c00);
        for (int j = 0; j < 16; ++j) {
            const int byte = 0x10 + (j % 8) * 0x22;
            CHECK(a.qs[j] == byte && s.qs[j] == byte);
        }
        unpack_kv_q4_asym_to_fp32(&a, y.data(), y.size(), backend);
        CHECK(y == x);
        unpack_kv_q4_sym_to_fp32(&s, y.data(), y.size(), backend);
        CHECK(y == x);
        x[1] = -6.5f;
        x[2] = -5.5f;
        pack_fp32_to_kv_q4_sym(x.data(), &s, x.size(), backend);
        CHECK(s.qs[0] == 0x20 && s.qs[1] == 0x32);
    }

    // Exercise both conversions via the constant-block offset, including
    // subnormal values. Packing canonicalizes either input zero to +0.
    for (unsigned bits = 0; bits <= 0xffff; ++bits) {
        if ((bits & 0x7c00) == 0x7c00) continue;
        x.fill(half(static_cast<std::uint16_t>(bits)));
        pack_fp32_to_kv_q4_asym(x.data(), &a, x.size(), Backend::Scalar);
        CHECK(a.scale == 0 && a.zero_min == (bits == 0x8000 ? 0 : bits));
        unpack_kv_q4_asym_to_fp32(&a, y.data(), y.size(), Backend::Scalar);
        CHECK(x == y);
    }
    for (unsigned bits = 0; bits < 0x7bff; ++bits) {
        const float low = half(static_cast<std::uint16_t>(bits));
        const float high = half(static_cast<std::uint16_t>(bits + 1));
        x.fill((low + high) * 0.5f);
        pack_fp32_to_kv_q4_asym(x.data(), &a, x.size());
        CHECK(a.zero_min == bits + (bits & 1));
    }
}

template<class F>
void dimension_checks() {
    typename F::Block block{};
    block.scale = 0x3c00;
    const auto before = block;
    std::array<float, 64> x{};
    x.fill(3.0f);
    const auto original = x;
    for (auto backend : backends) {
        for (std::size_t n : {0u, 1u, 31u, 33u, 63u}) {
            F::pack(x.data(), &block, n, backend);
            CHECK(std::memcmp(&block, &before, sizeof(block)) == 0);
            F::unpack(&block, x.data(), n, backend);
            CHECK(original == x);
            CHECK(F::dot(x.data(), &block, n, backend) == 0.0f);
            weighted_accum_kv_q4(x.data(), 0.5f, &block, n, backend);
            CHECK(original == x);
        }
    }
}

void dispatch() {
    CHECK(resolve_backend(Backend::Scalar) == Backend::Scalar);
    const Backend selected = resolve_backend();
    CHECK(selected == resolve_backend(Backend::AVX2));
#ifdef KV_INT4_TEST_AVX2
#if !defined(_MSC_VER)
    const bool supported = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    CHECK(selected == (supported ? Backend::AVX2 : Backend::Scalar));
#endif
#else
    CHECK(selected == Backend::Scalar);
#endif
    std::printf("Auto selected %s\n", selected == Backend::AVX2 ? "AVX2 + FMA" : "Scalar");
    dimension_checks<Asym>();
    dimension_checks<Sym>();
}

template<class F>
void verify(const float* src, const float* query, std::size_t dim) {
    using Block = typename F::Block;
    constexpr auto max_dim = 256u;
    std::array<Block, max_dim / group_size> expected{};
    F::pack(src, expected.data(), dim, Backend::Scalar);
    for (auto backend : backends) {
        std::array<Block, max_dim / group_size> packed{};
        F::pack(src, packed.data(), dim, backend);
        CHECK(std::memcmp(expected.data(), packed.data(), dim / group_size * sizeof(Block)) == 0);

        // Deliberately offset all float buffers from a SIMD boundary.
        alignas(32) std::array<float, max_dim + 2> decoded{}, acc{};
        float* y = decoded.data() + 1;
        float* out = acc.data() + 1;
        decoded.fill(-11);
        acc.fill(19);
        std::copy_n(query, dim, out);
        F::unpack(packed.data(), y, dim, backend);
        CHECK(decoded[0] == -11 && decoded[dim + 1] == -11);
        double dot = 0, magnitude = 0;
        for (std::size_t i = 0; i < dim; ++i) {
            const float ref = reference(packed[i / group_size], i % group_size);
            CHECK(y[i] == ref);
            const double term = static_cast<double>(query[i]) * ref;
            dot += term;
            magnitude += std::abs(term);
        }
        const double result = F::dot(query, packed.data(), dim, backend);
        CHECK(std::abs(result - dot) <= 1.5e-6 * magnitude + 1e-12);

        double total = 0;
        for (float w : {0.0f, -0.375f, 0.71f, 1.0f}) {
            weighted_accum_kv_q4(out, w, packed.data(), dim, backend);
            total += w;
            for (std::size_t i = 0; i < dim; ++i) {
                const double ref = query[i] + total * y[i];
                const double bound = 5e-7 * (std::abs(query[i]) + 3.0 * std::abs(y[i]));
                CHECK(std::abs(out[i] - ref) <= bound + 1e-12);
            }
            CHECK(acc[0] == 19 && acc[dim + 1] == 19);
        }
    }
}

void parity() {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1, 1);
    alignas(32) std::array<float, 257> x{}, query{};
    for (std::size_t dim : {64u, 128u, 192u, 256u}) {
        for (int trial = 0; trial < 80; ++trial) {
            for (std::size_t i = 1; i <= dim; ++i) {
                const float shift = static_cast<float>((i - 1) / group_size) - 3;
                x[i] = std::ldexp(shift + dist(rng), trial % 35 - 22);
                query[i] = dist(rng);
            }
            verify<Asym>(x.data() + 1, query.data() + 1, dim);
            verify<Sym>(x.data() + 1, query.data() + 1, dim);
        }
    }
}

template<class F>
void stability() {
    std::array<float, 32> x{}, query{}, y{};
    query.fill(0.75f);
    typename F::Block block{};
    for (const float constant : {0.0f, -0.0f, 5.25f, -3.125f, 0x1p-20f, 65504.0f}) {
        x.fill(constant);
        verify<F>(x.data(), query.data(), x.size());
        F::pack(x.data(), &block, x.size(), Backend::Auto);
        F::unpack(&block, y.data(), x.size(), Backend::Auto);
        for (float v : y) {
            CHECK(std::isfinite(v));
            CHECK(std::abs(v - constant) <= 0.0005f * std::abs(constant) + 3e-7f);
        }
        if (constant == 0) {
            CHECK(block.scale == 0);
            for (auto byte : block.qs) CHECK(byte == (std::is_same_v<F, Asym> ? 0 : 0x88));
        }
    }
    for (float outlier : {-65504.0f, -453.0f, 10000.0f, 65504.0f}) {
        x.fill(0.03125f);
        x[17] = outlier;
        verify<F>(x.data(), query.data(), x.size());
        F::pack(x.data(), &block, x.size(), Backend::Auto);
        F::unpack(&block, y.data(), x.size(), Backend::Auto);
        CHECK(std::abs(y[17] - outlier) < 0.001f * std::abs(outlier));
    }
    x.fill(-0.0f);
    x[0] = std::numeric_limits<float>::infinity();
    x[1] = -std::numeric_limits<float>::max();
    x[2] = std::numeric_limits<float>::quiet_NaN();
    verify<F>(x.data(), query.data(), x.size());
    F::pack(x.data(), &block, x.size(), Backend::Auto);
    auto clean = block;
    x[0] = 65504;
    x[1] = -65504;
    x[2] = 0;
    F::pack(x.data(), &clean, x.size(), Backend::Scalar);
    CHECK(std::memcmp(&block, &clean, sizeof(block)) == 0);
}

struct Metrics { double snr, peak; };

template<class F>
Metrics measure(const std::array<float, 256>& x) {
    std::array<typename F::Block, 8> packed{};
    std::array<float, 256> y{};
    F::pack(x.data(), packed.data(), x.size(), Backend::Auto);
    F::unpack(packed.data(), y.data(), y.size(), Backend::Auto);
    double signal = 0, noise = 0, peak = 0;
    for (std::size_t i = 0; i < x.size(); ++i) {
        const double err = static_cast<double>(x[i]) - y[i];
        signal += static_cast<double>(x[i]) * x[i];
        noise += err * err;
        peak = std::max(peak, std::abs(err));
    }
    CHECK(noise > 0.0);
    return {10.0 * std::log10(signal / noise), peak};
}

void quality() {
    std::array<float, 256> x{};
    std::mt19937 rng(722);
    for (float shift : {-4.f, 4.f}) {
        for (auto& v : x) v = shift + static_cast<float>(rng() % 65536) / 32768.f - 1.f;
        const auto a = measure<Asym>(x);
        const auto s = measure<Sym>(x);
        std::printf("Shift %+.0f  asym %.2f dB max %.5f  sym %.2f dB max %.5f\n",
                    shift, a.snr, a.peak, s.snr, s.peak);
        CHECK(a.snr > 38 && a.snr > s.snr + 10);
        CHECK(a.peak < 0.07 && a.peak < s.peak / 3);
    }
}
}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) return EXIT_FAILURE;
    const std::string_view suite(argv[1]);
    if (suite == "layout") layout();
    else if (suite == "dispatch") dispatch();
    else if (suite == "parity") parity();
    else if (suite == "stability") {
        stability<Asym>();
        stability<Sym>();
    } else if (suite == "quality") quality();
    else return EXIT_FAILURE;
    return EXIT_SUCCESS;
}
