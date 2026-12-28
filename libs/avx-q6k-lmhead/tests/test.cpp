// SPDX-License-Identifier: MIT
#include "avx_q6k_lmhead.hpp"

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
using namespace q6k;

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "line %d failed: %s\n", __LINE__, #expr); \
    std::exit(EXIT_FAILURE); \
} } while (false)

static_assert(QK_K == 256 && sizeof(BlockQ6K) == 210);
static_assert(offsetof(BlockQ6K, ql) == 0 && offsetof(BlockQ6K, qh) == 128);
static_assert(offsetof(BlockQ6K, scales) == 192 && offsetof(BlockQ6K, d) == 208);

bool identical(float a, float b) {
    return std::bit_cast<std::uint32_t>(a) == std::bit_cast<std::uint32_t>(b);
}

void format() {
    // Two independent hand-packed halves. Each plane has a distinct high
    // pair and low nibble, and the two 16-element scales may differ.
    std::int8_t codes[QK_K];
    constexpr std::int8_t planes[] = {-31, -14, 3, 20, 26, 11, -4, -19};
    const std::int8_t scales[] = {-128, 127, -3, 1, 0, -7, 32, 19,
                                  2, -6, 4, -5, 7, -100, 91, -1};
    for (std::size_t i = 0; i < QK_K; ++i) codes[i] = planes[i / 32];
    BlockQ6K w{};
    CHECK(pack_q6k(codes, scales, 0xb800, w));  // -0.5
    for (std::size_t j = 0; j < 32; ++j) {
        CHECK(w.ql[j] == 0x31 && w.ql[32 + j] == 0x42);
        CHECK(w.ql[64 + j] == 0xca && w.ql[96 + j] == 0xdb);
        CHECK(w.qh[j] == 0xe4 && w.qh[32 + j] == 0x1b);
    }
    CHECK(w.d == 0xb800 && std::memcmp(scales, w.scales, 16) == 0);
    std::array<float, QK_K> a{};
    CHECK(dequantize_q6k({&w, 1}, a));
    for (std::size_t i = 0; i < QK_K; ++i) {
        CHECK(a[i] == -0.5f * codes[i] * scales[i / 16]);
    }

    struct HalfCase { float value; std::uint16_t bits; };
    for (auto c : {HalfCase{4096, 0x3c00}, HalfCase{-4096, 0xbc00},
                   HalfCase{4098, 0x3c00}, HalfCase{4102, 0x3c02},
                   HalfCase{0x1p-12f, 1}, HalfCase{0x1p-13f, 0},
                   HalfCase{65504.f * 4096, 0x7bff}}) {
        a.fill(c.value);
        CHECK(quantize_q6k(a, {&w, 1}) && w.d == c.bits);
    }
    BlockQ8K act{};
    a.fill(0);
    CHECK(quantize_q6k(a, {&w, 1}) && dequantize_q6k({&w, 1}, a));
    CHECK(quantize_q8k(a, {&act, 1}) && act.d == 0);
    for (std::size_t i = 0; i < QK_K; ++i) CHECK(a[i] == 0 && act.qs[i] == 0);
    for (auto sum : act.bsums) CHECK(sum == 0);

    std::array<float, 2 * QK_K> input{}, decoded{};
    for (std::size_t i = 0; i < input.size(); ++i) {
        input[i] = static_cast<float>(static_cast<int>((i * 73) % 257) - 128) / 32;
    }
    BlockQ6K packed[2];
    BlockQ8K acts[2];
    CHECK(quantize_q6k(input, packed) && dequantize_q6k(packed, decoded));
    CHECK(quantize_q8k(input, acts));
    for (std::size_t b = 0; b < 2; ++b) {
        for (std::size_t g = 0; g < 16; ++g) {
            int sum = 0;
            for (std::size_t j = 0; j < 16; ++j) {
                const auto i = g * 16 + j;
                const auto idx = b * QK_K + i;
                CHECK(std::abs(decoded[idx] - input[idx]) < 0.16f);
                CHECK(std::abs(acts[b].d * acts[b].qs[i] - input[idx]) <= 0.032f);
                sum += acts[b].qs[i];
            }
            CHECK(sum == acts[b].bsums[g]);
        }
    }
}

void invalid() {
    constexpr auto huge = std::numeric_limits<std::size_t>::max();
    BlockQ6K w[2]{};
    BlockQ8K scratch[1]{};
    std::array<float, QK_K> x{};
    const auto bytes = std::as_bytes(std::span{w});
    LmHeadView v{bytes, 2, QK_K, sizeof(BlockQ6K)};
    CHECK(v.valid());
    std::array<float, 2> logits{123, 456};
    TopKEntry result[2]{};
    for (auto bad : {LmHeadView{}, LmHeadView{bytes, 0, QK_K, 210},
                     LmHeadView{bytes, 2, 0, 210}, LmHeadView{bytes, 2, 257, 210},
                     LmHeadView{bytes, 2, QK_K, 209}, LmHeadView{bytes, 2, QK_K, 0},
                     LmHeadView{bytes.first(419), 2, QK_K, 210},
                     LmHeadView{bytes, 2, QK_K, huge}, LmHeadView{bytes, huge, QK_K, 210},
                     LmHeadView{bytes, 1, huge - 255, huge}}) {
        CHECK(!bad.valid());
        CHECK(!lmhead_gemv_q6k(bad, 1, x, scratch, logits));
        CHECK(!lmhead_topk_q6k(bad, 1, x, scratch, result, 1));
    }
    std::array<float, 9 * QK_K> many_x{};
    BlockQ8K many_scratch[9]{};
    float many_out[18]{};
    CHECK(!lmhead_gemv_q6k(v, 9, many_x, many_scratch, many_out));
    CHECK(!lmhead_gemv_q6k(v, 0, x, scratch, logits));
    CHECK(!lmhead_gemv_q6k(v, 1, x, {}, logits));
    CHECK(!lmhead_gemv_q6k(v, 1, std::span{x}.first(255), scratch, logits));
    CHECK(!lmhead_gemv_q6k(v, 1, x, scratch, std::span{logits}.first(1)));
    CHECK(!lmhead_topk_q6k(v, 1, x, scratch, result, 0));
    CHECK(!lmhead_topk_q6k(v, 1, x, scratch, result, 3));
    CHECK(!lmhead_topk_q6k(v, 1, x, scratch, result, 1, 0));
    CHECK(!lmhead_topk_q6k(v, 1, x, scratch, {}, 1));
    CHECK(!lmhead_topk_q6k(v, 1, x, {}, result, 1));
    CHECK(backend_available(Backend::Auto) && backend_available(best_backend()));
    for (auto b : {Backend::AVX2, Backend::AVX_VNNI, static_cast<Backend>(99)}) {
        if (backend_available(b)) continue;
        CHECK(!lmhead_gemv_q6k(v, 1, x, scratch, logits, b));
        CHECK(!lmhead_topk_q6k(v, 1, x, scratch, result, 1, 1, b));
    }
    std::int8_t codes[QK_K]{}, scales[16]{};
    CHECK(!pack_q6k(codes, scales, 0x7c00, w[0]));
    CHECK(!pack_q6k(codes, {}, 0, w[0]));
    codes[10] = -33;
    CHECK(!pack_q6k(codes, scales, 0, w[0]));
    codes[10] = 32;
    CHECK(!pack_q6k(codes, scales, 0, w[0]));
    CHECK(!quantize_q6k(std::span{x}.first(255), w));
    CHECK(!quantize_q6k(x, {}));
    CHECK(!quantize_q8k(many_x, scratch));
    CHECK(!dequantize_q6k(w, x));
    x[1] = std::numeric_limits<float>::max();
    CHECK(!quantize_q6k(x, w));
    x[1] = std::numeric_limits<float>::infinity();
    CHECK(!quantize_q6k(x, w) && !quantize_q8k(x, scratch));
    x[1] = std::numeric_limits<float>::quiet_NaN();
    CHECK(!lmhead_gemv_q6k(v, 1, x, scratch, logits));
    CHECK(logits[0] == 123 && logits[1] == 456);
}

void extremes(Backend backend) {
    // Force -128 activation codes and the largest possible block dot.
    BlockQ6K w[2]{};
    BlockQ8K scratch[1];
    std::array<float, QK_K> x;
    x.fill(-128);
    std::array<std::int8_t, QK_K> codes;
    std::array<std::int8_t, 16> scales;
    codes.fill(-32);
    scales.fill(-128);
    CHECK(pack_q6k(codes, scales, 0x3c00, w[0]));
    codes.fill(31);
    scales.fill(127);
    CHECK(pack_q6k(codes, scales, 1, w[1]));
    LmHeadView view{std::as_bytes(std::span{w}), 2, QK_K, 210};
    float y[2];
    CHECK(lmhead_gemv_q6k(view, 1, x, scratch, y, backend));
    CHECK(y[0] == -32.f * -128 * -128 * 256);
    CHECK(y[1] == 31.f * 127 * -128 * 256 * 0x1p-24f);
}

void parity(Backend backend) {
    constexpr std::size_t vocab = 131, h = 3 * QK_K, blocks = h / QK_K;
    constexpr auto row_bytes = blocks * sizeof(BlockQ6K);
    constexpr auto stride = row_bytes + 5;
    std::vector<std::byte> storage(1 + (vocab - 1) * stride + row_bytes);
    auto bytes = std::span{storage}.subspan(1);
    LmHeadView view{bytes, vocab, h, stride};
    CHECK(view.valid());

    std::mt19937 rng(365);
    auto sample = [&] { return static_cast<float>(static_cast<int>(rng() % 65537) - 32768) / 8192; };
    std::vector<float> x(max_m * h), dequant(vocab * h);
    std::generate(x.begin(), x.end(), sample);
    std::fill_n(x.end() - h, h, 0.f);  // All scores tie for token eight.
    for (std::size_t r = 0; r < vocab; ++r) {
        BlockQ6K w[blocks];
        std::array<float, h> row;
        std::generate(row.begin(), row.end(), sample);
        CHECK(quantize_q6k(row, w));
        // A duplicate pair straddles several chunk boundaries.
        if (r == vocab - 1) std::memcpy(w, bytes.data(), row_bytes);
        std::memcpy(bytes.data() + r * stride, w, row_bytes);
        CHECK(dequantize_q6k(w, std::span{dequant}.subspan(r * h, h)));
    }
    std::vector<BlockQ8K> scratch(max_m * blocks);
    std::vector<float> gold(max_m * vocab);
    CHECK(lmhead_gemv_q6k(view, max_m, x, scratch, gold, Backend::Scalar));

    std::vector<TopKEntry> sorted(max_m * vocab);
    for (std::size_t t = 0; t < max_m; ++t) {
        for (std::size_t r = 0; r < vocab; ++r) {
            // Independent FP32 dequantization, accumulated in double.
            double sum = 0, norm = 0;
            for (std::size_t i = 0; i < h; ++i) {
                const auto& a = scratch[t * blocks + i / QK_K];
                const double product = static_cast<double>(dequant[r * h + i]) *
                                       a.d * a.qs[i % QK_K];
                sum += product;
                norm += std::abs(product);
            }
            const auto idx = t * vocab + r;
            CHECK(std::abs(sum - gold[idx]) <= norm * 5e-7);
            sorted[idx] = {static_cast<std::uint32_t>(r), gold[idx]};
        }
        auto row = std::span{sorted}.subspan(t * vocab, vocab);
        std::sort(row.begin(), row.end(), [](auto a, auto b) {
            return a.logit == b.logit ? a.token_id < b.token_id : a.logit > b.logit;
        });
    }
    for (std::size_t m = 1; m <= max_m; ++m) {
        std::vector<float> y(m * vocab);
        CHECK(lmhead_gemv_q6k(view, m, x, scratch, y, backend));
        for (std::size_t i = 0; i < y.size(); ++i) CHECK(identical(y[i], gold[i]));
        for (std::size_t k : {1u, 8u, 64u, 131u}) {
            std::vector<TopKEntry> top(m * k);
            for (std::size_t chunk : {1u, 13u, 64u, 512u}) {
                CHECK(lmhead_topk_q6k(view, m, x, scratch, top, k, chunk, backend));
                for (std::size_t t = 0; t < m; ++t) {
                    for (std::size_t j = 0; j < k; ++j) {
                        const auto a = top[t * k + j], b = sorted[t * vocab + j];
                        CHECK(a.token_id == b.token_id && identical(a.logit, b.logit));
                        if (t == max_m - 1) CHECK(a.token_id == j);
                    }
                }
            }
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    CHECK(argc == 2);
    const std::string_view suite = argv[1];
    if (suite == "format") format();
    else if (suite == "invalid") invalid();
    else {
        Backend backend = Backend::Auto;
        if (suite == "scalar") backend = Backend::Scalar;
        else if (suite == "avx2") backend = Backend::AVX2;
        else if (suite == "avx-vnni") backend = Backend::AVX_VNNI;
        else CHECK(suite == "auto");
        if (!backend_available(backend)) {
            std::puts("Backend unavailable in this build or on this CPU");
            return 77;
        }
        extremes(backend);
        parity(backend);
    }
}
