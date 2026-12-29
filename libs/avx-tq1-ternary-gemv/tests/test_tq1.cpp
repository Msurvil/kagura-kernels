// SPDX-License-Identifier: MIT
#include <tq1/tq1.hpp>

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
using namespace tq1;

[[noreturn]] void fail(const char* expression, int line) {
    std::fprintf(stderr, "line %d: %s\n", line, expression);
    std::exit(1);
}

#define CHECK(expr) do { if (!(expr)) fail(#expr, __LINE__); } while (false)

void test_packing() {
    static_assert(sizeof(BlockTQ1) == 54);
    static_assert(pack5({-1, 0, 1, -1, 1}) == 183);
    static_assert(unpack5(121) == TritGroup{0, 0, 0, 0, 0});
    std::array<bool, 243> seen{};
    for (int code = 0; code < 243; ++code) {
        const auto t = unpack5(static_cast<std::uint8_t>(code));
        int expected = 0;
        int factor = 1;
        for (int x : t) {
            CHECK(x >= -1 && x <= 1);
            expected += (x + 1) * factor;
            factor *= 3;
        }
        CHECK(expected == code);
        const auto packed = pack5(t);
        CHECK(packed == code && !seen[packed]);
        seen[packed] = true;
    }

    std::array<std::int8_t, block_size> src{}, dst{};
    for (std::size_t i = 0; i < block_size; ++i) {
        src[i] = 1;
        BlockTQ1 block;
        pack_tq1(src.data(), block, 0.25f);
        CHECK(block.d == 0x3400);
        const std::size_t base = i < 160 ? 0 : (i < 240 ? 160 : 240);
        const std::size_t lanes = i < 160 ? 32 : (i < 240 ? 16 : 4);
        const std::size_t byte = base / 5 + (i - base) % lanes;
        constexpr int powers[] = {1, 3, 9, 27, 81};
        for (std::size_t j = 0; j < 52; ++j) {
            const int zero = j < 48 ? 121 : 40;
            CHECK(block.qs[j] == zero + (byte == j ? powers[(i - base) / lanes] : 0));
        }
        unpack_tq1(block, dst.data());
        CHECK(src == dst);
        src[i] = 0;
    }

    // Check all finite binary16 encodings against an arithmetic reference.
    for (unsigned bits = 0; bits <= 0xffff; ++bits) {
        const auto half = static_cast<std::uint16_t>(bits);
        const float f = fp16_to_float(half);
        const int e = static_cast<int>((bits >> 10) & 31);
        const int frac = static_cast<int>(bits & 1023);
        CHECK(std::signbit(f) == (bits >= 0x8000));
        if (e == 31) {
            CHECK(frac ? std::isnan(f) : std::isinf(f));
        } else {
            const float mag = std::ldexp(static_cast<float>((e ? 1024 : 0) + frac),
                                         e ? e - 25 : -24);
            CHECK(std::abs(f) == mag);
            CHECK(float_to_fp16(f) == bits);
        }
    }
    CHECK(float_to_fp16(0x1p-25f) == 0);
    CHECK(float_to_fp16(0x1.8p-24f) == 2);
    CHECK(float_to_fp16(1.0f + 0x1p-11f) == 0x3c00);
    CHECK(float_to_fp16(1.0f + 3 * 0x1p-11f) == 0x3c02);
    CHECK(float_to_fp16(-65520.0f) == 0xfc00);
    CHECK(std::isnan(fp16_to_float(float_to_fp16(std::numeric_limits<float>::quiet_NaN()))));
}

void test_quantizer() {
    constexpr std::size_t count = 12;
    std::array<float, count * block_size> src{}, decoded{};
    std::array<BlockTQ1, count> blocks{};
    std::mt19937 random(123);
    for (std::size_t i = 0; i < block_size; ++i) {
        src[block_size + i] = 3.5f;
        src[2 * block_size + i] = -0.125f;
        constexpr float ties[] = {0.5f, -0.5f, 1.5f, -1.5f};
        src[3 * block_size + i] = ties[i % 4];
        src[4 * block_size + i] = i == 0 ? 128.0f : 0.0f;
        src[5 * block_size + i] = i % 2 ? 0x1p-24f : -0x1p-24f;
        src[6 * block_size + i] = std::numeric_limits<float>::max();
    }
    for (std::size_t i = 7 * block_size; i < src.size(); ++i)
        src[i] = static_cast<float>(static_cast<int>(random() % 8193) - 4096) / 701.0f;
    quantize_fp32_to_tq1(src.data(), blocks.data(), count);
    dequantize_tq1_to_fp32(blocks.data(), decoded.data(), count);

    for (std::size_t b = 0; b < count; ++b) {
        const auto base = b * block_size;
        double mean = 0;
        for (std::size_t i = 0; i < block_size; ++i) mean += std::abs(src[base + i]);
        mean /= block_size;
        CHECK(blocks[b].d == float_to_fp16(static_cast<float>(std::min(65504.0, mean))));
        const float d = fp16_to_float(blocks[b].d);
        std::int8_t t[block_size];
        unpack_tq1(blocks[b], t);
        for (std::size_t i = 0; i < block_size; ++i) {
            const double ratio = mean == 0 ? 0 : src[base + i] / mean;
            const auto expected = static_cast<int>(std::round(std::clamp(ratio, -1.0, 1.0)));
            CHECK(t[i] == expected);
            CHECK(decoded[base + i] == static_cast<float>(expected) * d);
        }
    }
}

void test_dispatch() {
    CHECK(backend_available(Backend::Auto));
    CHECK(backend_available(Backend::Scalar));
    CHECK(backend_available(best_backend()));
    CHECK(best_backend() == (backend_available(Backend::AVXVNNI) ? Backend::AVXVNNI :
                             backend_available(Backend::AVX2) ? Backend::AVX2 : Backend::Scalar));
    BlockTQ1 w{};
    BlockQ8 x{};
    float y = 11;
    CHECK(!gemv_tq1_q8(&w, &x, &y, 0, 1, 256));
    CHECK(!gemv_tq1_q8(&w, &x, &y, 17, 1, 256));
    CHECK(!gemv_tq1_q8(&w, &x, &y, 1, 0, 256));
    CHECK(!gemv_tq1_q8(&w, &x, &y, 1, 1, 0));
    CHECK(!gemv_tq1_q8(&w, &x, &y, 1, 1, 255));
    CHECK(!gemv_tq1_q8(&w, &x, &y, 1, std::numeric_limits<std::size_t>::max(), 256));
    CHECK(!gemv_tq1_q8(nullptr, &x, &y, 1, 1, 256));
    CHECK(!gemv_tq1_q8(&w, nullptr, &y, 1, 1, 256));
    CHECK(!gemv_tq1_q8(&w, &x, nullptr, 1, 1, 256));
    CHECK(!gemv_tq1_q8(&w, &x, &y, 1, 1, 256, static_cast<Backend>(99)));
    for (const auto backend : {Backend::AVX2, Backend::AVXVNNI}) {
        if (!backend_available(backend))
            CHECK(!gemv_tq1_q8(&w, &x, &y, 1, 1, 256, backend));
    }
    CHECK(y == 11);
    CHECK(gemv_tq1_q8(&w, &x, &y, 1, 1, 256));
    CHECK(y == 0);
}

void test_all_codes(Backend backend) {
    // Basis vectors expose every decoded lane independently, for every code.
    constexpr std::size_t n = 243;
    std::array<BlockTQ1, n> w{};
    for (std::size_t r = 0; r < n; ++r) {
        w[r].d = 0x3c00;
        for (std::size_t i = 0; i < 52; ++i)
            w[r].qs[i] = static_cast<std::uint8_t>((r + i) % (i < 48 ? 243 : 81));
    }
    std::array<float, max_batch * n> y{};
    for (std::size_t start = 0; start < block_size; start += max_batch) {
        std::array<BlockQ8, max_batch> x{};
        for (std::size_t i = 0; i < max_batch; ++i) {
            x[i].d = 1.0f;
            x[i].qs[start + i] = 1;
        }
        CHECK(gemv_tq1_q8(w.data(), x.data(), y.data(), max_batch, n, block_size, backend));
        for (std::size_t r = 0; r < n; ++r) {
            std::int8_t t[block_size];
            unpack_tq1(w[r], t);
            for (std::size_t i = 0; i < max_batch; ++i)
                CHECK(y[i * n + r] == t[start + i]);
        }
    }
}

void test_gemv(Backend backend) {
    constexpr std::size_t n = 11;
    constexpr std::size_t blocks = 9;
    constexpr std::size_t k = block_size * blocks;
    std::vector<BlockTQ1> w(n * blocks);
    std::vector<std::int8_t> raw(n * k);
    std::vector<BlockQ8> x(max_batch * blocks);
    std::mt19937 random(42);

    for (std::size_t r = 0; r < n; ++r) {
        for (std::size_t b = 0; b < blocks; ++b) {
            auto* t = raw.data() + r * k + b * block_size;
            for (std::size_t j = 0; j < block_size; ++j)
                t[j] = static_cast<std::int8_t>(static_cast<int>(r < 3 ? r : random() % 3) - 1);
            const float d = r < 3 ? 1.0f : static_cast<float>(random() % 500) / 97.0f;
            pack_tq1(t, w[r * blocks + b], d);
        }
    }
    for (std::size_t i = 0; i < max_batch; ++i) {
        for (std::size_t b = 0; b < blocks; ++b) {
            auto& a = x[i * blocks + b];
            a.d = i < 4 ? 1.0f : static_cast<float>(random() % 100) / 39.0f;
            for (std::size_t j = 0; j < block_size; ++j) {
                const int v = i == 0 ? -128 : i == 1 ? 127 : i == 2 ? 0 :
                              i == 3 ? static_cast<int>(j) - 128 : static_cast<int>(random() % 256) - 128;
                a.qs[j] = static_cast<std::int8_t>(v);
            }
        }
    }

    std::array<float, max_batch * n> reference{};
    CHECK(gemv_tq1_q8(w.data(), x.data(), reference.data(), max_batch, n, k, Backend::Scalar));
    for (std::size_t i = 0; i < max_batch; ++i) {
        for (std::size_t r = 0; r < n; ++r) {
            float expected = 0;
            for (std::size_t b = 0; b < blocks; ++b) {
                const auto& a = x[i * blocks + b];
                int dot = 0;
                for (std::size_t j = 0; j < block_size; ++j)
                    dot += raw[r * k + b * block_size + j] * a.qs[j];
                const float d = fp16_to_float(w[r * blocks + b].d) * a.d;
                expected += static_cast<float>(dot) * d;
            }
            CHECK(reference[i * n + r] == expected);
        }
    }
    for (std::size_t m = 1; m <= max_batch; ++m) {
        constexpr float guard = -0x1p30f;
        std::vector<float> y(m * n + 2, guard);
        CHECK(gemv_tq1_q8(w.data(), x.data(), y.data() + 1, m, n, k, backend));
        CHECK(y.front() == guard && y.back() == guard);
        for (std::size_t i = 0; i < m * n; ++i)
            CHECK(std::bit_cast<unsigned>(y[i + 1]) == std::bit_cast<unsigned>(reference[i]));
    }
}
}  // namespace

int main(int argc, char** argv) {
    CHECK(argc == 2);
    const std::string_view name(argv[1]);
    if (name == "packing") test_packing();
    else if (name == "quantizer") test_quantizer();
    else if (name == "dispatch") test_dispatch();
    else {
        for (const auto backend : {Backend::Scalar, Backend::Auto, Backend::AVX2, Backend::AVXVNNI}) {
            if (name != backend_name(backend)) continue;
            if (!backend_available(backend)) {
                std::printf("Skipping %s (unavailable on this CPU or compiler)\n", argv[1]);
                return 77;
            }
            test_all_codes(backend);
            test_gemv(backend);
            return 0;
        }
        return 1;
    }
    return 0;
}
