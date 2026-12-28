// SPDX-License-Identifier: MIT
#include "avx_q4k_moe.hpp"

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
using namespace avx_q4k_moe;

// Keep all checks active under -DNDEBUG.
#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "Check failed at line %d: %s\n", __LINE__, #expr); \
    std::exit(EXIT_FAILURE); \
} } while (false)

constexpr Backend backends[]{Backend::Scalar, Backend::AVX2, Backend::AVX_VNNI, Backend::Auto};

struct Generator {
    std::mt19937 rng{113};
    float sample() { return static_cast<float>(rng() >> 8) * 0x1p-23f - 1.0f; }

    std::vector<float> inputs(std::size_t n) {
        std::vector<float> x(n);
        for (float& v : x) v = sample();
        return x;
    }

    std::vector<BlockQ4K> matrix(std::size_t rows, std::size_t cols, std::size_t pad) {
        const auto stride = cols / QK_K + pad;
        std::vector<BlockQ4K> w(rows * stride - pad);
        const float scale = 1.0f / std::sqrt(static_cast<float>(cols));
        for (auto& block : w) {
            float values[QK_K];
            for (float& v : values) v = sample() * scale;
            block = quantize_q4k(values);
        }
        return w;
    }
};

void format() {
    static_assert(sizeof(BlockQ4K) == 144 && offsetof(BlockQ4K, qs) == 16);
    static_assert(sizeof(BlockQ8K) == 292 && offsetof(BlockQ8K, bsums) == 260);
    // Hand-encoded bytes exercise all four values of each pair of upper bits.
    BlockQ4K w{0x3800, 0x3400, {1, 66, 131, 255, 199, 136, 73, 10, 0xc4, 0xb5, 0xa6, 0x97}, {}};
    const ScalesMins expected{{1, 2, 3, 63, 4, 21, 38, 55}, {7, 8, 9, 10, 60, 43, 26, 9}};
    const auto fields = unpack_scales_mins(w);
    CHECK(std::memcmp(&fields, &expected, sizeof(fields)) == 0);
    BlockQ4K packed{};
    pack_scales_mins(packed, expected);
    CHECK(std::memcmp(w.scales, packed.scales, 12) == 0);
    for (int p = 0; p < 4; ++p) {
        for (int j = 0; j < 32; ++j) {
            w.qs[32 * p + j] = static_cast<std::uint8_t>(
                ((j + p) % 16) | (((31 - j + p) % 16) << 4));
        }
    }
    float y[QK_K];
    dequantize_q4k(w, y);
    for (int j = 0; j < 256; ++j) {
        const int g = j / 32;
        const int q = ((g % 2 == 0 ? j % 32 : 31 - j % 32) + g / 2) % 16;
        CHECK(y[j] == 0.5f * expected.scales[g] * q - 0.25f * expected.mins[g]);
    }
    w.d = 1;
    w.dmin = 0;
    dequantize_q4k(w, y);
    CHECK(y[1] == 0x1p-24f);
    w.d = 0xbc00;
    dequantize_q4k(w, y);
    CHECK(y[1] == -1.0f);

    Generator gen;
    float x[QK_K]{};
    BlockQ8K q8{};
    for (int trial = 0; trial < 100; ++trial) {
        for (float& v : x) {
            if (trial < 3) v = static_cast<float>(trial - 1);
            else if (trial == 3) v = 0.0001f * gen.sample();
            else v = 3.0f * gen.sample();
        }
        dequantize_q4k(quantize_q4k(x), y);
        quantize_q8k(x, q8);
        double mse = 0;
        for (int j = 0; j < 256; ++j) {
            const double err = y[j] - x[j];
            mse += err * err / 256;
            const double bound = trial < 3 ? 0.001 : trial == 3 ? 0.000013 : 0.26;
            if (std::abs(err) > bound) {
                const auto block = quantize_q4k(x);
                std::fprintf(stderr, "trial %d, index %d, x=%g y=%g d=%u dm=%u\n",
                             trial, j, x[j], y[j], static_cast<unsigned>(block.d),
                             static_cast<unsigned>(block.dmin));
            }
            CHECK(std::abs(err) <= bound);
            CHECK(std::abs(q8.d * q8.qs[j] - x[j]) <= std::abs(q8.d) + 1e-7f);
        }
        CHECK(std::sqrt(mse) < 0.13);
        for (int g = 0; g < 16; ++g) {
            int sum = 0;
            for (int j = 0; j < 16; ++j) sum += q8.qs[g * 16 + j];
            CHECK(sum == q8.bsums[g]);
        }
    }
    std::fill_n(x, QK_K, 1.0f);
    x[1] = -1.0f;
    quantize_q8k(x, q8);
    CHECK(q8.d == -1.0f / 128 && q8.qs[0] == -128 && q8.qs[1] == 127);
    std::fill_n(x, QK_K, 0.0f);
    quantize_q8k(x, q8);
    CHECK(q8.d == 0 && q8.qs[1] == 0 && q8.bsums[15] == 0);
}

void activations() {
    Generator gen;
    constexpr std::size_t count = 48;
    auto x = gen.inputs(count * QK_K);
    std::fill_n(x.begin(), QK_K, 0.0f);
    x[QK_K + 8] = -1;
    x[QK_K + 63] = 1;
    x[2 * QK_K + 1] = 1;
    x[2 * QK_K + 2] = -1;
    for (std::size_t j = 0; j < QK_K; ++j) {
        x[3 * QK_K + j] *= 0x1p-122f;
        x[4 * QK_K + j] *= std::numeric_limits<float>::max();
        x[5 * QK_K + j] = (static_cast<float>(j) - 127.5f) / 128.0f;
    }
    x[5 * QK_K + 255] = -1;
    x[6 * QK_K + 3] = std::numeric_limits<float>::infinity();
    std::vector<BlockQ8K> ref(count), out(count);
    CHECK(quantize_q8k(x, ref, Backend::Scalar) == Status::Ok);
    CHECK(ref[1].d > 0 && ref[2].d < 0 && std::isnan(ref[6].d));
    CHECK(quantize_q8k(std::span(x).subspan(1), out) == Status::InvalidArgument);
    CHECK(quantize_q8k(x, std::span(out).subspan(1)) == Status::InvalidArgument);
    for (auto b : backends) {
        if (!available(b)) {
            CHECK(quantize_q8k(x, out, b) == Status::UnsupportedBackend);
            continue;
        }
        CHECK(quantize_q8k(x, out, b) == Status::Ok);
        CHECK(std::memcmp(ref.data(), out.data(), count * sizeof(BlockQ8K)) == 0);
    }
}

void validation() {
    constexpr auto limit = std::numeric_limits<std::size_t>::max();
    constexpr std::size_t h = 512, i = 256;
    std::vector<BlockQ4K> w(512);
    const MatrixView wide{w.data(), w.size(), 2}, narrow{w.data(), w.size(), 1};
    const ExpertView expert{h, i, wide, wide, narrow};
    CHECK(expert.valid() && !ExpertView{}.valid());
    std::vector<float> x(h), y(h, 123.0f);
    std::vector<std::byte> buf(scratch_bytes(h, i, 1));
    auto check_bad = [&](ExpertView e) {
        CHECK(!e.valid());
        CHECK(forward(e, 1, x, y, buf) == Status::InvalidArgument);
    };
    auto e = expert;
    e.gate.data = nullptr; check_bad(e);
    e = expert; e.up.block_count--; check_bad(e);
    e = expert; e.gate.row_stride = 1; check_bad(e);
    e = expert; e.down.row_stride = 0; check_bad(e);
    e = expert; e.down.row_stride = limit; check_bad(e);
    e = expert; e.up.block_count = limit; check_bad(e);
    e = expert; e.inter_dim = 255; check_bad(e);
    e = expert; e.hidden_dim = 0; check_bad(e);
    e = expert; e.hidden_dim = h + 1; check_bad(e);
    e = expert; e.inter_dim = limit - 255; check_bad(e);
    CHECK(scratch_bytes(h, i, 0) == 0 && scratch_bytes(h, i, 9) == 0);
    CHECK(scratch_bytes(0, i, 1) == 0 && scratch_bytes(h, i + 1, 2) == 0);
    CHECK(scratch_bytes(limit - 255, i, 8) == 0 && scratch_bytes(h, limit - 255, 8) == 0);
    CHECK(forward(expert, 0, x, y, buf) == Status::InvalidArgument);
    CHECK(forward(expert, 9, x, y, buf) == Status::InvalidArgument);
    CHECK(forward(expert, 1, {}, y, buf) == Status::InvalidArgument);
    CHECK(forward(expert, 1, x, {}, buf) == Status::InvalidArgument);
    CHECK(forward(expert, 1, x, y, std::span(buf).subspan(1)) == Status::InsufficientScratch);
    CHECK(gemv_reference(wide, i, h, {}, y) == Status::InvalidArgument);
    BlockQ8K input[2]{};
    CHECK(matmul_q8k(wide, i, h, 2, input, y) == Status::InvalidArgument);
    CHECK(matmul_q8k(wide, i, h, 1, input, {}) == Status::InvalidArgument);
    CHECK(matmul_q8k(narrow, i, h, 1, input, y) == Status::InvalidArgument);
    CHECK(available(Backend::Auto) && available(Backend::Scalar));
    CHECK(best_backend() == (available(Backend::AVX_VNNI) ? Backend::AVX_VNNI :
                             available(Backend::AVX2) ? Backend::AVX2 : Backend::Scalar));
    for (auto b : {Backend::AVX2, Backend::AVX_VNNI, static_cast<Backend>(99)}) {
        if (!available(b)) {
            CHECK(forward(expert, 1, x, y, buf, b) == Status::UnsupportedBackend);
            CHECK(matmul_q8k(wide, i, h, 1, input, y, b) == Status::UnsupportedBackend);
        }
    }
    CHECK(std::all_of(y.begin(), y.end(), [](float v) { return v == 123.0f; }));
}

void kernels() {
    Generator gen;
    for (const auto cols : {256u, 768u, 2048u}) {
        constexpr std::size_t rows = 13, pad = 2;
        const std::size_t blocks = cols / QK_K;
        auto weights = gen.matrix(rows, cols, pad);
        const MatrixView w{weights.data(), weights.size(), blocks + pad};
        for (std::size_t m = 1; m <= max_tokens; ++m) {
            auto x = gen.inputs(m * cols);
            std::vector<BlockQ8K> q(m * blocks);
            for (std::size_t k = 0; k < q.size(); ++k) {
                auto* slice = x.data() + k * QK_K;
                quantize_q8k(std::span<const float, QK_K>(slice, QK_K), q[k]);
                for (std::size_t j = 0; j < QK_K; ++j) slice[j] = q[k].d * q[k].qs[j];
            }
            std::vector<float> ref(m * rows), scalar(m * rows);
            for (std::size_t t = 0; t < m; ++t) {
                CHECK(gemv_reference(w, rows, cols, std::span(x).subspan(t * cols, cols),
                                     std::span(ref).subspan(t * rows, rows)) == Status::Ok);
            }
            CHECK(matmul_q8k(w, rows, cols, m, q, scalar, Backend::Scalar) == Status::Ok);
            for (auto b : backends) {
                if (!available(b)) continue;
                std::vector<float> out(m * rows);
                CHECK(matmul_q8k(w, rows, cols, m, q, out, b) == Status::Ok);
                for (std::size_t j = 0; j < out.size(); ++j) {
                    CHECK(std::abs(out[j] - ref[j]) < 1e-5f);
                    CHECK(out[j] == scalar[j]);
                }
            }
        }
    }
    // Largest possible signed products and correction, including -128.
    BlockQ4K w{};
    w.d = w.dmin = 0x3c00;
    std::memset(w.scales, 255, sizeof(w.scales));
    std::memset(w.qs, 255, sizeof(w.qs));
    float x[QK_K];
    std::fill_n(x, QK_K, -128.0f);
    BlockQ8K q[1];
    quantize_q8k(x, q[0]);
    for (auto b : backends) {
        if (!available(b)) continue;
        float y[1];
        CHECK(matmul_q8k({&w, 1, 1}, 1, 256, 1, q, y, b) == Status::Ok);
        CHECK(y[0] == -128 * 256 * (15 * 63 - 63));
    }
}

// Compare the complete MLP against an independent path with FP32 activations.
void check_forward(std::size_t h, std::size_t i) {
    Generator gen;
    const auto gate = gen.matrix(i, h, 1), up = gen.matrix(i, h, 2), down = gen.matrix(h, i, 0);
    const ExpertView e{h, i, {gate.data(), gate.size(), h / QK_K + 1},
                       {up.data(), up.size(), h / QK_K + 2}, {down.data(), down.size(), i / QK_K}};
    CHECK(e.valid());
    const auto x = gen.inputs(h * max_tokens);
    std::vector<float> reference(h * max_tokens), a(i), b(i);
    for (std::size_t t = 0; t < max_tokens; ++t) {
        const auto token = std::span(x).subspan(t * h, h);
        CHECK(gemv_reference(e.gate, i, h, token, a) == Status::Ok);
        CHECK(gemv_reference(e.up, i, h, token, b) == Status::Ok);
        for (std::size_t j = 0; j < i; ++j) a[j] *= b[j] / (1.0f + std::exp(-a[j]));
        CHECK(gemv_reference(e.down, h, i, a, std::span(reference).subspan(t * h, h)) == Status::Ok);
    }
    for (std::size_t m = 1; m <= max_tokens; ++m) {
        const auto bytes = scratch_bytes(h, i, m);
        std::vector<std::byte> storage(bytes + 2, std::byte{42});
        const auto scratch = std::span(storage).subspan(1, bytes);
        std::vector<float> scalar(m * h);
        CHECK(forward(e, m, x, scalar, scratch, Backend::Scalar) == Status::Ok);
        double err = 0, energy = 0;
        for (std::size_t j = 0; j < scalar.size(); ++j) {
            const double diff = scalar[j] - reference[j];
            err += diff * diff;
            energy += reference[j] * reference[j];
        }
        CHECK(std::sqrt(err / energy) < 0.025);
        for (auto backend : backends) {
            if (!available(backend)) continue;
            auto y = x;
            CHECK(forward(e, m, y, y, scratch, backend) == Status::Ok);
            CHECK(std::equal(scalar.begin(), scalar.end(), y.begin()));
            CHECK(std::equal(y.begin() + m * h, y.end(), x.begin() + m * h));
            CHECK(storage.front() == std::byte{42} && storage.back() == std::byte{42});
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 2) return EXIT_FAILURE;
    std::printf("Scalar enabled, AVX2 %s, AVX-VNNI %s\n",
                available(Backend::AVX2) ? "enabled" : "unavailable",
                available(Backend::AVX_VNNI) ? "enabled" : "unavailable");
    const std::string_view suite(argv[1]);
    if (suite == "format") format();
    else if (suite == "activations") activations();
    else if (suite == "validation") validation();
    else if (suite == "kernels") kernels();
    else if (suite == "forward") {
        check_forward(256, 256);
        check_forward(768, 512);
        check_forward(512, 768);
    } else return EXIT_FAILURE;
}
