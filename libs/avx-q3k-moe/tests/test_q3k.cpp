// SPDX-License-Identifier: MIT
#include <q3k/q3k.hpp>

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
using namespace q3k;
using std::size_t;

#define CHECK(condition) do { if (!(condition)) { \
    std::fprintf(stderr, "line %d: %s failed\n", __LINE__, #condition); \
    std::exit(1); \
} } while (false)

static_assert(sizeof(BlockQ3K) == 110 && offsetof(BlockQ3K, d) == 108);
static_assert(offsetof(BlockQ3K, qs) == 32 && offsetof(BlockQ3K, scales) == 96);
static_assert(std::is_trivially_copyable_v<ExpertView>);

constexpr Backend backends[]{Backend::Scalar, Backend::AVX2, Backend::AVXVNNI, Backend::Auto};

double relative_error(std::span<const float> ref, std::span<const float> actual) {
    CHECK(ref.size() == actual.size());
    double norm = 0, error = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double diff = static_cast<double>(actual[i]) - ref[i];
        norm += static_cast<double>(ref[i]) * ref[i];
        error += diff * diff;
    }
    return std::sqrt(error / norm);
}

std::vector<float> samples(size_t n) {
    std::vector<float> a(n);
    std::mt19937 rng(78342);
    std::normal_distribution<float> dist;
    for (auto& v : a) v = dist(rng);
    return a;
}

std::vector<float> expand(std::span<const BlockQ8K> blocks) {
    std::vector<float> a(blocks.size() * QK_K);
    for (size_t b = 0; b < blocks.size(); ++b) {
        const auto& q = blocks[b];
        for (size_t g = 0; g < 16; ++g) {
            int sum = 0;
            for (size_t i = g * 16; i < (g + 1) * 16; ++i) {
                a[b * QK_K + i] = q.d * q.qs[i];
                sum += q.qs[i];
            }
            CHECK(q.bsums[g] == sum);
        }
    }
    return a;
}

void format() {
    // Four 2-bit planes per half. Adjacent columns have opposite bit patterns.
    BlockQ3K wire{{}, {}, {0x80,0x91,0xa2,0xb3,0xc4,0xd5,0xe6,0xf7,
                           0xe4,0x39,0x4e,0x93}, 0xb800};
    for (int j = 0; j < 32; ++j) {
        wire.hmask[j] = j % 2 ? 0x0f : 0xf0;
        wire.qs[j] = j % 2 ? 0x1b : 0xe4;
        wire.qs[j + 32] = j % 2 ? 0xe4 : 0x1b;
    }
    std::int8_t codes[256], scales[16];
    constexpr int columns[8][2] = {{-4,3}, {-3,2}, {-2,1}, {-1,0},
                                    {3,-4}, {2,-3}, {1,-2}, {0,-1}};
    float decoded[256];
    CHECK(dequantize_q3k({&wire, 1}, decoded));
    for (int g = 0; g < 16; ++g) {
        scales[g] = static_cast<std::int8_t>(g + 16 * ((g / 4 + g % 4) % 4) - 32);
        for (int i = g * 16; i < (g + 1) * 16; ++i) {
            codes[i] = static_cast<std::int8_t>(columns[i / 32][i % 2]);
            CHECK(decoded[i] == -0.5f * scales[g] * codes[i]);
        }
    }
    BlockQ3K packed;
    CHECK(pack_q3k(codes, scales, wire.d, packed));
    CHECK(std::memcmp(&packed, &wire, sizeof(wire)) == 0);
    codes[4] = 4;
    CHECK(!pack_q3k(codes, scales, 0, packed));
    codes[4] = -5;
    CHECK(!pack_q3k(codes, scales, 0, packed));
    codes[4] = 0;
    scales[4] = -33;
    CHECK(!pack_q3k(codes, scales, 0, packed));
    scales[4] = 32;
    CHECK(!pack_q3k(codes, scales, 0, packed));

    const auto a = samples(64 * QK_K);
    std::vector<float> approx(a.size());
    std::vector<BlockQ3K> w(64);
    std::vector<BlockQ8K> q(64);
    CHECK(quantize_q3k(a, w));
    CHECK(dequantize_q3k(w, approx));
    CHECK(quantize_q8k(a, q));
    const auto e3 = relative_error(a, approx);
    const auto e8 = relative_error(a, expand(q));
    std::printf("relative RMS Q3_K %.6f Q8_K %.6f\n", e3, e8);
    CHECK(e3 < 0.18);
    CHECK(e8 < 0.01);

    // Exactly representable constant, zero, half subnormal and maximum scale.
    for (const float value : {0.f, 1.f, -1.f, 0x1p-17f, -65504.f * 128.f}) {
        std::fill_n(decoded, QK_K, value);
        CHECK(quantize_q3k(decoded, w));
        CHECK(quantize_q8k(decoded, q));
        CHECK(dequantize_q3k({w.data(), 1}, decoded));
        for (float v : decoded) CHECK(v == value);
        for (float v : expand({q.data(), 1})) CHECK(v == value);
    }
    decoded[5] = std::numeric_limits<float>::infinity();
    CHECK(!quantize_q3k(decoded, w));
    CHECK(!quantize_q8k(decoded, q));
    decoded[5] = std::numeric_limits<float>::quiet_NaN();
    CHECK(!quantize_q3k(decoded, w));
    CHECK(!quantize_q8k(decoded, q));
    CHECK(!quantize_q3k({decoded, 255}, w));
    CHECK(!quantize_q8k({decoded, 255}, q));
    CHECK(!quantize_q3k(a, {w.data(), 63}));
    CHECK(!quantize_q8k(a, {q.data(), 63}));
    CHECK(!dequantize_q3k(w, decoded));
}

// Deliberately odd base, odd stride and no extra bytes following the final block.
struct Weights {
    size_t rows, cols, stride;
    std::vector<std::byte> storage;
    Weights(size_t r, size_t c, unsigned seed)
        : rows(r), cols(c), stride(c / QK_K * 110 + 7), storage(1 + r * stride - 7) {
        std::mt19937 rng(seed);
        constexpr std::uint16_t steps[]{0x1200, 0x9333, 0x1000, 0x9000, 0x0001, 0x11ef};
        for (size_t row = 0; row < rows; ++row) {
            for (size_t b = 0; b < cols / QK_K; ++b) {
                BlockQ3K w;
                for (auto& v : w.hmask) v = static_cast<std::uint8_t>(rng());
                for (auto& v : w.qs) v = static_cast<std::uint8_t>(rng());
                for (auto& v : w.scales) v = static_cast<std::uint8_t>(rng());
                w.d = steps[rng() % std::size(steps)];
                std::memcpy(storage.data() + 1 + row * stride + b * 110, &w, sizeof(w));
            }
        }
    }
    MatrixView view() const {
        return {std::span(storage).subspan(1), rows, cols, stride};
    }
};

void validation() {
    Weights gate(256, 512, 3), up(256, 512, 4), down(512, 256, 5);
    const ExpertView e{gate.view(), up.view(), down.view()};
    CHECK(e.valid());
    CHECK(!ExpertView{}.valid());
    const auto reject = [](ExpertView bad) {
        CHECK(!bad.valid());
        CHECK(!scratch_bytes(bad, 1));
        CHECK(!forward(bad, 1, {}, {}, {}));
    };
    auto bad = e;
    bad.gate.cols = 511;
    reject(bad);
    bad = e;
    bad.gate.rows = 0;
    reject(bad);
    bad = e;
    bad.up.cols = 256;
    CHECK(bad.up.valid());
    reject(bad);
    bad = e;
    bad.down.rows = 511;
    CHECK(bad.down.valid());
    reject(bad);
    bad = e;
    bad.up.data = {};
    reject(bad);
    bad = e;
    bad.down.data = bad.down.data.first(bad.down.data.size() - 1);
    reject(bad);
    bad = e;
    bad.gate.stride_bytes = 219;
    reject(bad);
    bad = e;
    bad.up.stride_bytes = 0;
    reject(bad);
    bad = e;
    bad.down.stride_bytes = std::numeric_limits<size_t>::max();
    reject(bad);
    bad = e;
    bad.down.rows = std::numeric_limits<size_t>::max();
    reject(bad);

    const auto x = samples(512);
    std::vector<float> y(512, 42);
    std::vector<BlockQ8K> q(2);
    CHECK(quantize_q8k(x, q));
    std::vector<std::byte> tmp(scratch_bytes(e, 1));
    CHECK(!forward(e, 1, x, y, std::span(tmp).subspan(1)));
    CHECK(!forward(e, 1, std::span(x).subspan(1), y, tmp));
    CHECK(!forward(e, 1, x, std::span(y).subspan(1), tmp));
    for (auto m : {0u, 9u}) {
        CHECK(!scratch_bytes(e, m));
        CHECK(!forward(e, m, x, y, tmp));
        CHECK(!matvec(e.gate, m, q, y));
    }
    CHECK(!matvec(e.up, 1, {q.data(), 1}, y));
    CHECK(!matvec(e.up, 1, q, {y.data(), 255}));
    CHECK(!gemv_f32(e.up, {x.data(), 511}, y));
    CHECK(!gemv_f32(e.up, x, {y.data(), 255}));
    CHECK(!backend_available(static_cast<Backend>(77)));
    CHECK(!matvec(e.gate, 1, q, y, static_cast<Backend>(77)));
    CHECK(backend_available(best_backend()));
    CHECK(backend_available(Backend::Auto));
    CHECK(backend_available(Backend::Scalar));
    const auto best = backend_available(Backend::AVXVNNI) ? Backend::AVXVNNI :
                      backend_available(Backend::AVX2) ? Backend::AVX2 : Backend::Scalar;
    CHECK(best_backend() == best);
    for (auto backend : backends) {
        if (backend_available(backend)) continue;
        CHECK(!matvec(e.gate, 1, q, y, backend));
        CHECK(!forward(e, 1, x, y, tmp, backend));
    }
    for (auto v : y) CHECK(v == 42);
}

void parity() {
    const Weights weights(37, 5 * QK_K, 67);
    const auto w = weights.view();
    CHECK(w.valid());
    for (size_t m = 1; m <= max_tokens; ++m) {
        auto x = samples(m * w.cols);
        for (size_t i = 0; i < x.size(); i += QK_K) {
            x[i] = 12;
            x[i + 1] = -12;
        }
        std::vector<BlockQ8K> q(x.size() / QK_K);
        CHECK(quantize_q8k(x, q));
        CHECK(q[0].qs[0] == -128 && q[0].qs[1] == 127);
        const auto expanded = expand(q);
        std::vector<float> oracle(m * w.rows), ref(oracle.size()), out(oracle.size());
        for (size_t t = 0; t < m; ++t) {
            CHECK(gemv_f32(w, std::span(expanded).subspan(t * w.cols),
                           std::span(oracle).subspan(t * w.rows)));
        }
        CHECK(matvec(w, m, q, ref, Backend::Scalar));
        CHECK(relative_error(oracle, ref) < 5e-6);
        for (auto backend : backends) {
            if (!backend_available(backend)) continue;
            std::fill(out.begin(), out.end(), 0);
            CHECK(matvec(w, m, q, out, backend));
            CHECK(ref == out);
        }
    }
    // Maximal negative codes/scales and signed activation endpoint.
    BlockQ3K block{};
    block.d = 0x3c00;
    MatrixView extreme{std::as_bytes(std::span(&block, 1)), 1, QK_K, 110};
    BlockQ8K q{};
    q.d = 1;
    std::fill_n(q.qs, 256, static_cast<std::int8_t>(-128));
    std::fill_n(q.bsums, 16, static_cast<std::int16_t>(-2048));
    for (auto backend : backends) {
        if (!backend_available(backend)) continue;
        float out;
        CHECK(matvec(extreme, 1, {&q, 1}, {&out, 1}, backend));
        CHECK(out == -4194304.f);
    }
    std::printf("AVX2 %s, AVX-VNNI %s\n", backend_available(Backend::AVX2) ? "tested" : "unavailable",
                backend_available(Backend::AVXVNNI) ? "tested" : "unavailable");
}

void expert() {
    for (size_t h : {256u, 512u}) {
        const size_t i = 768 - h;
        Weights gate(i, h, 11), up(i, h, 12), down(h, i, 13);
        const ExpertView e{gate.view(), up.view(), down.view()};
        CHECK(e.valid());
        const auto x = samples(max_tokens * h);
        std::vector<float> oracle(x.size()), g(i), u(i);
        for (size_t t = 0; t < max_tokens; ++t) {
            auto token = std::span(x).subspan(t * h, h);
            CHECK(gemv_f32(e.gate, token, g));
            CHECK(gemv_f32(e.up, token, u));
            for (size_t j = 0; j < i; ++j) {
                g[j] = static_cast<float>(g[j] * u[j] / (1.0 + std::exp(-static_cast<double>(g[j]))));
            }
            CHECK(gemv_f32(e.down, g, std::span(oracle).subspan(t * h, h)));
        }

        for (size_t m = 1; m <= max_tokens; ++m) {
            const size_t n = scratch_bytes(e, m);
            std::vector<std::byte> scratch(n + 2, std::byte{0x5a});
            auto tmp = std::span(scratch).subspan(1, n);
            std::vector<float> ref(m * h), out(ref.size());
            CHECK(forward(e, m, x, ref, tmp, Backend::Scalar));
            CHECK(relative_error(std::span(oracle).first(m * h), ref) < 0.035);
            for (auto backend : backends) {
                if (!backend_available(backend)) continue;
                std::fill(out.begin(), out.end(), 0);
                CHECK(forward(e, m, x, out, tmp, backend));
                CHECK(out == ref);
                CHECK(scratch.front() == std::byte{0x5a} && scratch.back() == std::byte{0x5a});
            }
        }
    }
}
} // namespace

int main(int argc, char** argv) {
    CHECK(argc == 2);
    const std::string_view suite(argv[1]);
    if (suite == "format") format();
    else if (suite == "validation") validation();
    else if (suite == "parity") parity();
    else if (suite == "expert") expert();
    else return 2;
}
