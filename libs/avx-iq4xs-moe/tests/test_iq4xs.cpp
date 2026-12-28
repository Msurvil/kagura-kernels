// SPDX-License-Identifier: MIT
#include <avx_iq4xs_moe/iq4xs.hpp>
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

#if defined(IQ4XS_TEST_VNNI_MODEL)
void vnni_model(iq4xs::MatrixView, const iq4xs::BlockQ8K*, float*, std::size_t) noexcept;
#endif

namespace {
using namespace iq4xs;
using Floats = std::vector<float>;
constexpr Backend backends[]{Backend::Scalar, Backend::AVX2, Backend::AVXVNNI, Backend::Auto};

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "line %d: %s failed\n", __LINE__, #expr); std::exit(1); \
} } while (false)

std::mt19937 rng(47);

Floats inputs(std::size_t n) {
    Floats x(n);
    for (auto& v : x) v = static_cast<float>(int(rng() % 20001) - 10000) / 10000.f;
    return x;
}

double relative_error(const Floats& ref, const Floats& actual) {
    CHECK(ref.size() == actual.size());
    double signal = 0, noise = 0;
    for (std::size_t j = 0; j < ref.size(); ++j) {
        signal += double(ref[j]) * ref[j];
        const double diff = double(ref[j]) - actual[j];
        noise += diff * diff;
    }
    CHECK(signal > 0);
    return std::sqrt(noise / signal);
}

// Odd start, padding between rows, and exactly enough bytes for the last row.
struct Weights {
    std::vector<std::byte> storage;
    MatrixView view;
    Weights(std::size_t rows, std::size_t cols, std::size_t pad = 7) {
        const auto width = cols / QK_K * sizeof(BlockIQ4XS);
        const auto stride = width + pad;
        storage.resize(1 + (rows - 1) * stride + width);
        auto data = std::span(storage).subspan(1);
        for (auto& v : data) v = static_cast<std::byte>(rng() & 255);
        for (std::size_t r = 0; r < rows; ++r) {
            for (std::size_t b = 0; b < cols / QK_K; ++b) {
                const auto d = static_cast<std::uint16_t>(0x0400 | (rng() & 0x83ff));
                std::memcpy(&data[r * stride + b * sizeof(BlockIQ4XS)], &d, 2);
            }
        }
        view = {data, rows, cols, stride};
    }
};

void format() {
    static_assert(sizeof(BlockIQ4XS) == 136 && sizeof(BlockQ8K) == 292);
    constexpr int table[]{-127, -104, -83, -65, -49, -35, -22, -10,
                          1, 13, 25, 38, 53, 69, 89, 113};
    CHECK(std::equal(std::begin(table), std::end(table), kvalues_iq4nl));
    std::array<std::int8_t, 8> scales{-32, -19, -14, -1, 4, 11, 17, 31};
    std::array<std::uint8_t, QK_K> idx{};
    for (unsigned j = 0; j < QK_K; ++j)
        idx[j] = static_cast<std::uint8_t>(j % 32 < 16 ? j % 16 : 15 - j % 16);
    BlockIQ4XS b{};
    CHECK(pack_iq4xs(0xb800, scales, idx, b));
    const unsigned char header[]{0, 0xb8, 0x50, 0xfa, 0xd0, 0xf2, 0xb4, 0xf1};
    CHECK(std::memcmp(&b, header, 8) == 0);
    for (unsigned j = 0; j < 128; ++j)
        CHECK(b.qs[j] == (j % 16) + 16 * (15 - j % 16));
    std::array<float, QK_K> decoded{};
    dequantize_iq4xs(b, decoded);
    float expected = 0;
    for (unsigned j = 0; j < QK_K; ++j) {
        const float v = -0.5f * scales[j / 32] * static_cast<float>(table[idx[j]]);
        CHECK(decoded[j] == v);
        expected += v * static_cast<float>(j % 3);
    }
    std::array<float, QK_K> x{};
    for (unsigned j = 0; j < QK_K; ++j) x[j] = static_cast<float>(j % 3);
    const MatrixView w{std::as_bytes(std::span(&b, 1)), 1, QK_K, sizeof b};
    float result{};
    CHECK(gemv_fp32(w, x, {&result, 1}) && result == expected);
    b.d = 1;
    dequantize_iq4xs(b, decoded);
    CHECK(decoded[0] == 4064.f * 0x1p-24f);
    b.d = 0xfbff;
    dequantize_iq4xs(b, decoded);
    CHECK(decoded[0] == -65504.f * 4064.f);
    scales[3] = 32;
    CHECK(!pack_iq4xs(0, scales, idx, b));
    scales[3] = -33;
    CHECK(!pack_iq4xs(0, scales, idx, b));
    scales[3] = 0;
    idx.back() = 16;
    CHECK(!pack_iq4xs(0, scales, idx, b));
}

void quantization() {
    std::array<float, QK_K> x{}, deq{};
    BlockIQ4XS b{};
    BlockQ8K q{};
    CHECK(quantize_iq4xs(x, b) && b.d == 0);
    dequantize_iq4xs(b, deq);
    CHECK(x == deq);
    CHECK(quantize_q8_k(x, {&q, 1}) && q.d == 0);
    for (auto s : q.bsums) CHECK(s == 0);
    x[0] = -127;
    x[1] = 127;
    CHECK(quantize_q8_k(x, {&q, 1}));
    CHECK(q.d == 1 && q.qs[0] == -127 && q.qs[1] == 127);
    CHECK(!quantize_q8_k(x, {}));
    CHECK(!quantize_q8_k(std::span(x).first(255), {&q, 1}));
    x[2] = std::numeric_limits<float>::infinity();
    CHECK(!quantize_q8_k(x, {&q, 1}) && !quantize_iq4xs(x, b));
    x[2] = std::numeric_limits<float>::quiet_NaN();
    CHECK(!quantize_q8_k(x, {&q, 1}) && !quantize_iq4xs(x, b));

    // Exactly representable groups with a normal or subnormal shared scale.
    for (const float scale : {1.f, 0x1p-14f, 0x1p-19f, 0x1p-24f}) {
        for (unsigned j = 0; j < QK_K; ++j) x[j] = scale * kvalues_iq4nl[j % 16];
        CHECK(quantize_iq4xs(x, b));
        dequantize_iq4xs(b, deq);
        CHECK(x == deq);
    }

    auto data = inputs(80 * QK_K);
    Floats iq(data.size()), q8(data.size());
    std::vector<BlockQ8K> blocks(data.size() / QK_K);
    for (std::size_t j = 0; j < data.size(); ++j)
        data[j] *= std::ldexp(1.f, int(j / QK_K % 12) - int(j / 32 % 5) - 3);
    CHECK(quantize_q8_k(data, blocks));
    for (std::size_t k = 0; k < blocks.size(); ++k) {
        CHECK(quantize_iq4xs(std::span(data).subspan(k * QK_K).first<QK_K>(), b));
        dequantize_iq4xs(b, std::span(iq).subspan(k * QK_K).first<QK_K>());
        for (unsigned g = 0; g < 16; ++g) {
            int sum = 0;
            for (unsigned j = 16 * g; j < 16 * (g + 1); ++j) {
                sum += blocks[k].qs[j];
                q8[k * QK_K + j] = blocks[k].qs[j] * blocks[k].d;
            }
            CHECK(sum == blocks[k].bsums[g]);
        }
    }
    const auto weight_err = relative_error(data, iq);
    const auto activation_err = relative_error(data, q8);
    std::printf("IQ4_XS relative L2 %.6f, Q8_K %.6f\n", weight_err, activation_err);
    CHECK(weight_err < 0.09 && activation_err < 0.009);
}

void validation() {
    Weights a(256, 512), b(512, 256);
    const ExpertView good{a.view, a.view, b.view};
    CHECK(good.valid() && !ExpertView{}.valid());
    auto bad = good;
    bad.gate.bytes = bad.gate.bytes.first(bad.gate.bytes.size() - 1);
    CHECK(!bad.valid() && scratch_bytes(bad, 1) == 0);
    bad = good;
    bad.up.stride_bytes = 271;
    CHECK(!bad.valid());
    bad = good;
    bad.gate.stride_bytes = 0;
    CHECK(!bad.valid());
    bad = good;
    bad.gate.cols = 511;
    CHECK(!bad.gate.valid());
    bad = good;
    bad.up.rows = 255;
    CHECK(bad.up.valid() && !bad.valid());
    bad = good;
    bad.down = bad.gate;
    CHECK(!bad.valid());
    bad = good;
    bad.down.rows = std::numeric_limits<std::size_t>::max();
    CHECK(!bad.valid());
    bad = good;
    bad.down.stride_bytes = std::numeric_limits<std::size_t>::max() - 1;
    CHECK(!bad.valid());
    CHECK(!scratch_bytes(good, 0) && !scratch_bytes(good, 9));
    auto x = inputs(512);
    Floats y(512, 123.f);
    std::vector<std::byte> scratch(scratch_bytes(good, 1));
    CHECK(!forward(bad, x, y, 1, scratch));
    CHECK(!forward(good, x, y, 0, scratch));
    CHECK(!forward(good, x, y, 1, std::span(scratch).subspan(1)));
    CHECK(!forward(good, std::span(x).subspan(1), y, 1, scratch));
    CHECK(!forward(good, x, std::span(y).subspan(1), 1, scratch));
    CHECK(!forward(good, x, y, 1, scratch, static_cast<Backend>(99)));
    CHECK(y[0] == 123.f);
    std::array<BlockQ8K, 2> q{};
    CHECK(!gemv(good.gate, q, y, 0) && !gemv(good.gate, q, y, 9));
    CHECK(!gemv(good.gate, q, y, 2) && !gemv(good.gate, q, {}, 1));
    CHECK(!gemv_fp32(good.gate, x, y, 2) && !gemv_fp32(good.gate, x, {}, 1));
}

Floats expand_q8(const Floats& x) {
    std::vector<BlockQ8K> q(x.size() / QK_K);
    CHECK(quantize_q8_k(x, q));
    Floats out(x.size());
    for (std::size_t j = 0; j < x.size(); ++j)
        out[j] = q[j / QK_K].d * q[j / QK_K].qs[j % QK_K];
    return out;
}

void parity() {
    CHECK(available(Backend::Scalar) && available(Backend::Auto) && available(best_backend()));
    std::printf("Auto selected %s\n", backend_name(best_backend()));
    for (auto backend : backends) {
        if (!available(backend)) std::printf("%s unavailable\n", backend_name(backend));
    }
    Weights weights(13, 768);
    const auto w = weights.view;
    for (std::size_t m = 1; m <= 8; ++m) {
        const auto x = inputs(w.cols * m);
        std::vector<BlockQ8K> q(x.size() / QK_K);
        CHECK(quantize_q8_k(x, q));
        Floats oracle(m * w.rows), reference(oracle.size());
        CHECK(gemv_fp32(w, expand_q8(x), oracle, m));
        CHECK(gemv(w, q, reference, m, Backend::Scalar));
        CHECK(relative_error(oracle, reference) < 2e-6);
#if defined(IQ4XS_TEST_VNNI_MODEL)
        if (available(Backend::AVX2)) {
            Floats modeled(reference.size());
            vnni_model(w, q.data(), modeled.data(), m);
            CHECK(modeled == reference);
        }
#endif
        for (auto backend : backends) {
            Floats y(reference.size(), 42);
            CHECK(gemv(w, q, y, m, backend) == available(backend));
            if (available(backend)) CHECK(y == reference);
            else CHECK(y.front() == 42);
        }
    }
    // Worst case for pair saturation, sign transfer, and the unsigned VNNI bias.
    BlockIQ4XS block{};
    block.d = 0x3c00;
    const MatrixView one{std::as_bytes(std::span(&block, 1)), 1, QK_K, sizeof block};
    BlockQ8K a{};
    a.d = 1;
    std::fill_n(a.qs, QK_K, std::int8_t(-128));
    std::fill_n(a.bsums, 16, std::int16_t(-2048));
    for (auto backend : backends) {
        if (!available(backend)) continue;
        for (const auto code : {0, 255}) {
            std::memset(block.qs, code, 128);
            float value = 0;
            CHECK(gemv(one, {&a, 1}, {&value, 1}, 1, backend));
            CHECK(value == -32.f * 256 * (-128) * (code ? 113 : -127));
#if defined(IQ4XS_TEST_VNNI_MODEL)
            if (backend == Backend::AVX2) {
                float modeled{};
                vnni_model(one, &a, &modeled, 1);
                CHECK(modeled == value);
            }
#endif
        }
    }
}

Floats reference_expert(ExpertView e, const Floats& x, std::size_t m, bool round_inputs) {
    const auto input = round_inputs ? expand_q8(x) : x;
    Floats gate(m * e.gate.rows), up(gate.size()), y(x.size());
    CHECK(gemv_fp32(e.gate, input, gate, m));
    CHECK(gemv_fp32(e.up, input, up, m));
    for (std::size_t j = 0; j < gate.size(); ++j)
        gate[j] = gate[j] * up[j] / (1.f + std::exp(-gate[j]));
    if (round_inputs) gate = expand_q8(gate);
    CHECK(gemv_fp32(e.down, gate, y, m));
    return y;
}

void expert() {
    for (const std::size_t h : {256u, 512u}) {
        const auto i = 768 - h;
        Weights gate(i, h), up(i, h, 3), down(h, i, 0);
        const ExpertView e{gate.view, up.view, down.view};
        CHECK(e.valid());
        for (std::size_t m = 1; m <= 8; ++m) {
            const auto x = inputs(m * h);
            const auto n = scratch_bytes(e, m);
            std::vector<std::byte> buf(n + 2, std::byte{0xca});
            const auto scratch = std::span(buf).subspan(1, n);
            Floats reference(x.size());
            CHECK(forward(e, x, reference, m, scratch, Backend::Scalar));
            CHECK(relative_error(reference_expert(e, x, m, true), reference) < 0.002);
            CHECK(relative_error(reference_expert(e, x, m, false), reference) < 0.03);
            for (auto backend : backends) {
                Floats y(x.size());
                CHECK(forward(e, x, y, m, scratch, backend) == available(backend));
                if (available(backend)) CHECK(y == reference);
                CHECK(buf.front() == std::byte{0xca} && buf.back() == std::byte{0xca});
            }
        }
    }
}
} // namespace

int main(int argc, char** argv) {
    CHECK(argc == 2);
    const std::string_view which(argv[1]);
    if (which == "format") format();
    else if (which == "quantization") quantization();
    else if (which == "validation") validation();
    else if (which == "parity") parity();
    else if (which == "expert") expert();
    else return 2;
}
