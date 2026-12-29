// SPDX-License-Identifier: MIT
#include "avx_q2k_moe/q2k.hpp"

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
using namespace q2k;
using Bytes = std::vector<std::byte>;
using Floats = std::vector<float>;

[[noreturn]] void fail(const char* expr, int line) {
    std::fprintf(stderr, "Line %d failed: %s\n", line, expr);
    std::exit(EXIT_FAILURE);
}
#define CHECK(expr) do { if (!(expr)) fail(#expr, __LINE__); } while (false)

constexpr Backend backends[] = {Backend::Scalar, Backend::AVX2, Backend::AVXVNNI};
constexpr auto invalid = Status::invalid_argument;
constexpr auto ok = Status::ok;
static_assert(sizeof(BlockQ2K) == 84 && QK_K == 256);
static_assert(std::is_trivially_copyable_v<ExpertView>);

std::mt19937 rng(1089);

Floats random_input(std::size_t size) {
    Floats x(size);
    for (auto& v : x) v = static_cast<float>(rng() % 20001) * 0.0001f - 1.0f;
    return x;
}

void near(std::span<const float> a, std::span<const float> b, float tol = 1e-5f) {
    CHECK(a.size() == b.size());
    for (std::size_t j = 0; j < a.size(); ++j) {
        if (!(std::abs(a[j] - b[j]) <= tol * (1 + std::abs(b[j])))) {
            std::fprintf(stderr, "Mismatch at %zu: %.9g vs %.9g\n", j, a[j], b[j]);
            fail("near", __LINE__);
        }
    }
}

double relative_rms(std::span<const float> actual, std::span<const float> expected) {
    CHECK(actual.size() == expected.size());
    double err = 0, ref = 0;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        const double diff = actual[i] - expected[i];
        err += diff * diff;
        ref += static_cast<double>(expected[i]) * expected[i];
    }
    CHECK(ref > 0);
    return std::sqrt(err / ref);
}

// Deliberate one-byte misalignment, odd row stride and no final padding.
struct Weights {
    std::size_t rows, cols, stride;
    Bytes data;

    Weights(std::size_t r, std::size_t c)
        : rows(r), cols(c), stride(c / QK_K * 84 + 5), data(1 + r * stride - 5) {
        for (std::size_t row = 0; row < r; ++row) {
            for (std::size_t k = 0; k < c / QK_K; ++k) {
                BlockQ2K block;
                for (auto& sm : block.scales) sm = static_cast<std::uint8_t>(rng());
                for (auto& v : block.qs) v = static_cast<std::uint8_t>(rng());
                block.d = static_cast<std::uint16_t>(0x1800 + rng() % 256);
                block.dmin = static_cast<std::uint16_t>(0x1a00 + rng() % 256);
                std::memcpy(data.data() + 1 + row * stride + k * 84, &block, 84);
            }
        }
    }

    MatrixView view() const {
        return {std::span(data).subspan(1), rows, cols, stride};
    }
};

struct Expert {
    Weights gate, up, down;
    Expert(std::size_t h, std::size_t i) : gate(i, h), up(i, h), down(h, i) {}
    ExpertView view() const { return {gate.view(), up.view(), down.view()}; }
};

void layout() {
    std::uint8_t codes[256], scales[16];
    for (std::size_t g = 0; g < 16; ++g) scales[g] = static_cast<std::uint8_t>(0xf0 - g * 15);
    for (std::size_t i = 0; i < 256; ++i)
        codes[i] = static_cast<std::uint8_t>(i < 128 ? i / 32 : 7 - i / 32);
    codes[31] = 2;
    codes[128 + 17 + 64] = 0;
    BlockQ2K block{};
    CHECK(pack_q2k(codes, scales, 0x3800, 0x3400, block) == ok);
    const auto* raw = reinterpret_cast<const unsigned char*>(&block);
    CHECK(std::memcmp(raw, scales, 16) == 0);
    for (std::size_t j = 0; j < 32; ++j) {
        CHECK(raw[16 + j] == (j == 31 ? 0xe6 : 0xe4));
        CHECK(raw[48 + j] == (j == 17 ? 0x0b : 0x1b));
    }
    CHECK(raw[80] == 0 && raw[81] == 0x38 && raw[82] == 0 && raw[83] == 0x34);
    Floats w(256);
    CHECK(dequantize_q2k({&block, 1}, w) == ok);
    for (std::size_t i = 0; i < 256; ++i) {
        const float g = static_cast<float>(i / 16);
        CHECK(w[i] == 0.5f * g * codes[i] - 0.25f * (15 - g));
    }
    block.d = 0x8001;
    block.dmin = 0;
    CHECK(dequantize_q2k({&block, 1}, w) == ok);
    CHECK(w[32] == -0x1p-23f);
    codes[255] = 4;
    CHECK(pack_q2k(codes, scales, 0, 0, block) == invalid);
}

void format() {
    layout();
    auto x = random_input(256 * 32);
    std::vector<BlockQ2K> w(32);
    std::vector<BlockQ8K> q(32);
    Floats y(x.size());
    CHECK(quantize_q2k(x, w) == ok);
    CHECK(dequantize_q2k(w, y) == ok);
    CHECK(relative_rms(y, x) < 0.31);
    for (std::size_t i = 0; i < x.size(); ++i) CHECK(std::abs(y[i] - x[i]) < 0.35f);
    CHECK(quantize_q8k(x, q) == ok);
    for (std::size_t b = 0; b < q.size(); ++b) {
        for (std::size_t g = 0; g < 16; ++g) {
            int sum = 0;
            for (std::size_t j = 16 * g; j < 16 * g + 16; ++j) {
                sum += q[b].qs[j];
                y[256 * b + j] = q[b].d * q[b].qs[j];
                CHECK(std::abs(y[256 * b + j] - x[256 * b + j]) <= q[b].d * 0.501f);
            }
            CHECK(sum == q[b].sums[g]);
        }
    }
    CHECK(relative_rms(y, x) < 0.0042);
    for (float v : {0.0f, 2.0f, -2.0f, 45 * 0x1p-24f}) {
        std::fill(x.begin(), x.end(), v);
        CHECK(quantize_q2k(x, w) == ok);
        CHECK(dequantize_q2k(w, y) == ok);
        near(y, x, v == 0.0f || std::abs(v) < 0.01f ? 0.0f : 0.001f);
        CHECK(quantize_q8k(x, q) == ok);
        CHECK(std::abs(q[0].d * q[0].qs[0] - v) < 1e-6f);
    }
    x[32] = std::numeric_limits<float>::infinity();
    CHECK(quantize_q2k(x, w) == Status::non_finite);
    x[32] = std::numeric_limits<float>::quiet_NaN();
    CHECK(quantize_q8k(x, q) == Status::non_finite);
    CHECK(quantize_q2k(std::span(x).first(255), w) == invalid);
    CHECK(quantize_q8k({}, q) == invalid);
    CHECK(quantize_q2k(x, std::span(w).first(31)) == invalid);
    CHECK(quantize_q8k(x, std::span(q).first(31)) == invalid);
    CHECK(dequantize_q2k(w, std::span(y).first(255)) == invalid);
}

void validation() {
    Expert storage(512, 256);
    const auto e = storage.view();
    CHECK(e.valid());
    Floats x(512), y(512);
    const auto n = scratch_bytes(e, 1);
    CHECK(n != 0);
    Bytes scratch(n);
    auto reject = [&](ExpertView bad) {
        CHECK(!bad.valid());
        CHECK(scratch_bytes(bad, 1) == 0);
        CHECK(forward(bad, x, 1, y, scratch) == invalid);
    };
    reject({});
    auto bad = e;
    bad.gate.cols = 511;
    reject(bad);
    bad = e;
    bad.up.rows = 0;
    reject(bad);
    bad = e;
    bad.down.rows = 256;
    CHECK(bad.down.valid());
    reject(bad);
    bad = e;
    bad.up.cols = 256;
    CHECK(bad.up.valid());
    reject(bad);
    bad = e;
    bad.gate.row_stride_bytes = 167;
    reject(bad);
    bad = e;
    bad.gate.rows = std::numeric_limits<std::size_t>::max();
    reject(bad);
    bad = e;
    bad.up.row_stride_bytes = std::numeric_limits<std::size_t>::max();
    reject(bad);
    bad = e;
    bad.down.data = bad.down.data.first(bad.down.data.size() - 1);
    reject(bad);
    bad = e;
    bad.gate.data = {};
    reject(bad);
    BlockQ8K a[2]{};
    for (std::size_t m : {0u, 9u}) {
        CHECK(scratch_bytes(e, m) == 0);
        CHECK(forward(e, x, m, y, scratch) == invalid);
        CHECK(matmul(e.gate, a, m, y) == invalid);
    }
    CHECK(forward(e, x, 1, y, std::span(scratch).first(n - 1)) == Status::insufficient_scratch);
    CHECK(forward(e, std::span(x).first(511), 1, y, scratch) == invalid);
    CHECK(forward(e, x, 1, std::span(y).first(511), scratch) == invalid);
    CHECK(matmul(bad.gate, a, 1, y) == invalid);
    CHECK(matmul(e.gate, {a, 1}, 1, y) == invalid);
    CHECK(matmul(e.gate, a, 1, std::span(y).first(255)) == invalid);
    CHECK(gemv_f32(e.gate, {}, y) == invalid);
    CHECK(gemv_f32(e.gate, x, {}) == invalid);
    CHECK(available(Backend::Auto) && available(Backend::Scalar));
    Backend best = Backend::Scalar;
    for (auto b : backends) {
        if (available(b)) best = b;
        else {
            CHECK(matmul(e.gate, a, 1, y, b) == Status::unsupported_backend);
            CHECK(forward(e, x, 1, y, scratch, b) == Status::unsupported_backend);
        }
    }
    CHECK(best_backend() == best);
    CHECK(!available(static_cast<Backend>(99)));
    x[0] = std::numeric_limits<float>::quiet_NaN();
    CHECK(forward(e, x, 1, y, scratch) == Status::non_finite);
}

void oracle() {
    constexpr std::size_t h = 768, rows = 37;
    const auto x = random_input(h);
    const auto weights = random_input(rows * h);
    std::vector<BlockQ2K> blocks(rows * h / QK_K);
    CHECK(quantize_q2k(weights, blocks) == ok);
    const auto matrix = MatrixView::dense(blocks, rows, h);
    Floats decoded(weights.size()), expected(rows), actual(rows);
    CHECK(dequantize_q2k(blocks, decoded) == ok);
    for (std::size_t r = 0; r < rows; ++r) {
        double sum = 0;
        for (std::size_t i = 0; i < h; ++i)
            sum += static_cast<double>(decoded[r * h + i]) * x[i];
        expected[r] = static_cast<float>(sum);
    }
    CHECK(gemv_f32(matrix, x, actual) == ok);
    near(actual, expected, 2e-5f);

    std::vector<BlockQ8K> q(h / QK_K);
    CHECK(quantize_q8k(x, q) == ok);
    Floats reconstructed(h);
    for (std::size_t i = 0; i < h; ++i)
        reconstructed[i] = q[i / QK_K].d * q[i / QK_K].qs[i % QK_K];
    Floats reference(rows);
    CHECK(gemv_f32(matrix, reconstructed, reference) == ok);
    for (auto b : backends) {
        if (!available(b)) continue;
        CHECK(matmul(matrix, q, 1, actual, b) == ok);
        near(actual, reference, 3e-5f);
        CHECK(relative_rms(actual, expected) < 0.01);
    }
}

void extremes(Backend backend) {
    BlockQ2K w{};
    std::fill_n(w.scales, 16, 0xff);
    std::fill_n(w.qs, 64, 0xff);
    w.d = 0x3c00;
    w.dmin = 0x3800;
    const auto matrix = MatrixView::dense({&w, 1}, 1, 256);
    BlockQ8K q[8];
    for (int t = 0; t < 8; ++t) {
        const int v = t % 2 ? -128 : 127;
        q[t].d = 1.0f;
        std::fill_n(q[t].qs, 256, static_cast<std::int8_t>(v));
        std::fill_n(q[t].sums, 16, static_cast<std::int16_t>(16 * v));
    }
    Floats y(8);
    CHECK(matmul(matrix, q, 8, y, backend) == ok);
    for (std::size_t t = 0; t < 8; ++t)
        CHECK(y[t] == (45.0f - 7.5f) * 256 * q[t].qs[0]);

    // Mutating the owner's bytes must immediately change the same view.
    w.d = 0;
    CHECK(matmul(matrix, q, 1, y, backend) == ok);
    CHECK(y[0] == -7.5f * 256 * 127);
}

void parity(Backend backend) {
    extremes(backend);
    Expert storage(768, 512);
    auto e = storage.view();
    for (std::size_t m = 1; m <= max_tokens; ++m) {
        const auto x = random_input(m * 768);
        std::vector<BlockQ8K> q(m * 3);
        CHECK(quantize_q8k(x, q) == ok);
        Floats truth(m * 512), result(truth.size());
        CHECK(matmul(e.gate, q, m, truth, Backend::Scalar) == ok);
        CHECK(matmul(e.gate, q, m, result, backend) == ok);
        near(result, truth);
        for (std::size_t t = 0; t < m; ++t) {
            Floats single(512);
            CHECK(matmul(e.gate, std::span(q).subspan(t * 3, 3), 1, single, backend) == ok);
            near(single, std::span(truth).subspan(t * 512, 512));
        }
        truth.resize(x.size());
        result.resize(x.size());
        Bytes scratch(scratch_bytes(e, m));
        CHECK(forward(e, x, m, truth, scratch, Backend::Scalar) == ok);
        CHECK(forward(e, x, m, result, scratch, backend) == ok);
        near(result, truth);
    }
}

void forward_test() {
    constexpr std::size_t h = 256, i = 512, m = 5;
    Expert storage(h, i);
    auto e = storage.view();
    auto x = random_input(h * m);
    Floats reference(h * m), gate(i), up(i), result(h * m);
    // Independent all-FP32 execution on decoded weights.
    for (std::size_t t = 0; t < m; ++t) {
        const auto input = std::span(x).subspan(t * h, h);
        CHECK(gemv_f32(e.gate, input, gate) == ok);
        CHECK(gemv_f32(e.up, input, up) == ok);
        for (std::size_t j = 0; j < i; ++j)
            gate[j] = up[j] * gate[j] / (1.0f + std::exp(-gate[j]));
        CHECK(gemv_f32(e.down, gate, std::span(reference).subspan(t * h, h)) == ok);
    }
    const auto n = scratch_bytes(e, m);
    Bytes bytes(n + 2, std::byte{0x5a});
    auto scratch = std::span(bytes).subspan(1, n);
    CHECK(forward(e, x, m, result, scratch) == ok);
    CHECK(relative_rms(result, reference) < 0.025);
    CHECK(forward(e, x, m, x, scratch) == ok);
    near(x, result);
    CHECK(bytes.front() == std::byte{0x5a} && bytes.back() == std::byte{0x5a});
}

}  // namespace

int main(int argc, char** argv) {
    CHECK(argc == 2);
    const std::string_view name(argv[1]);
    if (name == "format") format();
    else if (name == "validation") validation();
    else if (name == "oracle") oracle();
    else if (name == "forward") forward_test();
    else {
        CHECK(name == "scalar" || name == "avx2" || name == "avx-vnni");
        const auto backend = name == "scalar" ? Backend::Scalar :
                             name == "avx2" ? Backend::AVX2 : Backend::AVXVNNI;
        if (!available(backend)) {
            std::printf("%s unavailable on this build or host\n", argv[1]);
            return 77;
        }
        parity(backend);
    }
}
