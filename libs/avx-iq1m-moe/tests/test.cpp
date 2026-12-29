// SPDX-License-Identifier: MIT
#include <avx_iq1m/iq1m.hpp>
#include <avx_iq1m/grid.hpp>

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

#if defined(IQ1M_TEST_VNNI_MODEL)
void vnni_model(avx_iq1m::MatrixView, const avx_iq1m::BlockQ8K*, float*, std::size_t) noexcept;
#endif

namespace {
using namespace avx_iq1m;
constexpr Backend modes[]{Backend::Scalar, Backend::AVX2, Backend::AVXVNNI, Backend::Auto};

[[noreturn]] void fail(int line, const char* expression) {
    std::fprintf(stderr, "line %d failed: %s\n", line, expression);
    std::exit(1);
}
#define CHECK(expr) do { if (!(expr)) fail(__LINE__, #expr); } while (false)

void test_grid() {
    static_assert(sizeof(BlockIQ1M) == 56);
    static_assert(iq1s_grid.size() == 2048 && iq1s_grid[0].size() == 8);
    static_assert(iq1s_grid[0][0] == -1 && iq1s_grid[2047][7] == 1);
    int previous = -1;
    std::uint64_t hash = 14695981039346656037ull;
    for (const auto& entry : iq1s_grid) {
        int rank = 0, stride = 1;
        for (int x : entry) {
            CHECK(x == -1 || x == 0 || x == 1);
            rank += (x + 1) * stride;
            stride *= 3;
            hash ^= static_cast<std::uint8_t>(x);
            hash *= 1099511628211ull;
        }
        CHECK(rank > previous);
        previous = rank;
    }
    CHECK(hash == 0x6703ed863501ae2eull);
}

void test_layout() {
    // Literal little-endian block. Its scale words start with codes 0..7.
    BlockIQ1M raw{{0, 255, 0, 0}, {0xf0, 0x81},
                  {0x88, 0x16, 0xac, 0x2f, 0, 0xa0, 0xff, 0x3f}};
    auto codes = unpack_block(raw);
    CHECK(codes.scale_f16 == 0x3a21);
    CHECK(codes.indices[0] == 0 && codes.indices[1] == 2047);
    CHECK(codes.indices[2] == 256 && codes.indices[3] == 0);
    CHECK(codes.negative_delta == 10);
    for (unsigned i = 0; i < 8; ++i) CHECK(codes.scales[i] == i);
    std::array<float, QK_K> out;
    dequantize(raw, out);
    constexpr float d = 1569.0f / 2048.0f;
    CHECK(out[0] == -0.875f * d && out[8] == 0.875f * d);
    CHECK(out[16] == -0.875f * 3 * d && out[17] == 0.125f * 3 * d);
    CHECK(out[18] == 1.125f * 3 * d && out[24] == -1.125f * 3 * d);
    CHECK(out[255] == -0.875f * 15 * d);
    BlockIQ1M packed{};
    CHECK(pack_block(codes, packed));
    CHECK(std::memcmp(&packed, &raw, sizeof raw) == 0);
    codes.indices[31] = 2048;
    CHECK(!pack_block(codes, packed));
    codes.indices[31] = 0;
    codes.scales[12] = 8;
    CHECK(!pack_block(codes, packed));
    CHECK(std::memcmp(&packed, &raw, sizeof raw) == 0);

    for (const auto& [bits, value] : std::array<std::pair<std::uint16_t, float>, 6>{{
            {0, 0}, {1, 0x1p-24f}, {0x400, 0x1p-14f}, {0x3c00, 1},
            {0xc000, -2}, {0x7bff, 65504}}}) {
        BlockCodes c{};
        c.scale_f16 = bits;
        CHECK(pack_block(c, packed));
        dequantize(packed, out);
        CHECK(out[0] == -0.875f * value);
    }
    std::mt19937 rng(99);
    for (int rep = 0; rep < 1000; ++rep) {
        for (auto& b : std::as_writable_bytes(std::span{&raw, 1})) b = std::byte(rng() & 255);
        CHECK(pack_block(unpack_block(raw), packed));
        CHECK(std::memcmp(&packed, &raw, sizeof raw) == 0);
    }
}

void test_quantizers() {
    std::mt19937 rng(77);
    std::array<float, QK_K> x{}, y{};
    BlockIQ1M block;
    BlockQ8K q;
    CHECK(quantize_block(x, block));
    dequantize(block, y);
    CHECK(x == y);
    CHECK(quantize_q8k(x, {&q, 1}));
    CHECK(q.d == 0 && q.qs[255] == 0 && q.bsums[0] == 0);
    CHECK(!quantize_q8k(std::span(x).first(255), {&q, 1}));
    CHECK(!quantize_q8k(x, {}));
    for (int trial = 0; trial < 3; ++trial) {
        for (std::size_t i = 0; i < x.size(); ++i) {
            if (trial == 0) x[i] = std::uniform_real_distribution<float>(-1, 1)(rng);
            if (trial == 1) x[i] = 0.003f * std::normal_distribution<float>()(rng);
            if (trial == 2) x[i] = 12.0f * std::sin(0.4f * static_cast<float>(i));
        }
        CHECK(quantize_block(x, block));
        dequantize(block, y);
        CHECK(quantize_q8k(x, {&q, 1}));
        double norm = 0, err = 0;
        for (std::size_t i = 0; i < x.size(); ++i) {
            const double diff = x[i] - y[i];
            err += diff * diff;
            norm += x[i] * x[i];
            CHECK(std::fabs(x[i] - q.qs[i] * q.d) <= 0.5001f * std::fabs(q.d));
        }
        std::printf("case %d, relative L2 error %.6f\n", trial, std::sqrt(err / norm));
        CHECK(err < 0.48 * 0.48 * norm);
        for (unsigned g = 0; g < 16; ++g) {
            int sum = 0;
            for (unsigned j = 0; j < 16; ++j) sum += q.qs[g * 16 + j];
            CHECK(q.bsums[g] == sum);
        }
    }
    x.fill(0x1p-23f);
    CHECK(quantize_block(x, block));
    dequantize(block, y);
    CHECK(std::fabs(x[0] - y[0]) < 0.5f * x[0]);
    x.fill(0);
    x[0] = 127;
    x[1] = -127;
    x[2] = 1.5f;
    CHECK(quantize_q8k(x, {&q, 1}));
    CHECK(q.d == -1 && q.qs[0] == -127 && q.qs[1] == 127 && q.qs[2] == -2);
    x[42] = std::numeric_limits<float>::infinity();
    CHECK(!quantize_q8k(x, {&q, 1}));
    CHECK(!quantize_block(x, block));
}

// Mapped-style buffers have a one-byte prefix, seven bytes between rows,
// and no padding past the last row. Random fields cover both delta signs.
struct Matrix {
    std::vector<std::byte> storage;
    MatrixView view;

    Matrix(std::size_t rows, std::size_t cols, unsigned seed) {
        std::mt19937 rng(seed);
        const auto width = cols / QK_K * sizeof(BlockIQ1M);
        const auto stride = width + 7;
        storage.resize(1 + (rows - 1) * stride + width);
        view = {std::span(storage).subspan(1), rows, cols, stride};
        for (std::size_t r = 0; r < rows; ++r) {
            for (std::size_t k = 0; k < cols / QK_K; ++k) {
                BlockCodes c{};
                c.scale_f16 = static_cast<std::uint16_t>(0x1600 + rng() % 1024);
                for (auto& s : c.scales) s = static_cast<std::uint8_t>(rng() % 8);
                for (auto& v : c.indices) v = static_cast<std::uint16_t>(rng() % 2048);
                c.negative_delta = static_cast<std::uint32_t>(rng());
                BlockIQ1M block;
                CHECK(pack_block(c, block));
                std::memcpy(storage.data() + 1 + stride*r + k*sizeof block, &block, sizeof block);
            }
        }
    }
};

void test_views() {
    ExpertView empty;
    CHECK(!empty.valid() && scratch_bytes(empty, 1) == 0);
    Matrix a(256, 512, 21), b(512, 256, 15);
    const ExpertView e{a.view, a.view, b.view};
    CHECK(e.valid());
    for (int i = 0; i < 10; ++i) {
        auto bad = e;
        switch (i) {
            case 0: bad.up.rows = 0; break;
            case 1: bad.up.cols = 255; break;
            case 2: bad.gate.stride_bytes = 111; break;
            case 3: bad.down.bytes = bad.down.bytes.subspan(1); break;
            case 4: bad.up.rows--; break;
            case 5: bad.down.rows--; break;
            case 6: bad.gate.cols = 256; break;
            case 7: bad.gate.rows = std::numeric_limits<std::size_t>::max(); break;
            case 8: bad.up.stride_bytes = std::numeric_limits<std::size_t>::max(); break;
            case 9: bad.gate.bytes = {}; break;
        }
        CHECK(!bad.valid());
        CHECK(scratch_bytes(bad, 1) == 0);
        CHECK(!forward(bad, {}, {}, 1, {}));
    }
    CHECK(!scratch_bytes(e, 0) && !scratch_bytes(e, 9));
    std::vector<float> x(512), y(512);
    std::vector<std::byte> scratch(scratch_bytes(e, 1));
    CHECK(!forward(e, x, y, 1, std::span(scratch).subspan(1)));
    CHECK(!forward(e, x, {}, 1, scratch));
    CHECK(!forward(e, {}, y, 1, scratch));
    CHECK(!forward(e, x, y, 9, scratch));
    CHECK(!forward(e, x, y, 1, scratch, static_cast<Backend>(99)));
    CHECK(!gemv_fp32(a.view, x, y));
    CHECK(!matmul(a.view, {}, y, 1));
    CHECK(!matmul(a.view, {}, {}, 0));
    CHECK(available(Backend::Scalar) && available(Backend::Auto));
    CHECK(best_backend() == (available(Backend::AVXVNNI) ? Backend::AVXVNNI :
                            (available(Backend::AVX2) ? Backend::AVX2 : Backend::Scalar)));
}

std::vector<float> activations(std::size_t n) {
    std::mt19937 rng(298);
    std::vector<float> data(n);
    for (auto& x : data) x = std::uniform_real_distribution<float>(-1.f, 1.f)(rng);
    return data;
}

void check_matmul(MatrixView w, const std::vector<BlockQ8K>& q, std::size_t m) {
    std::vector<float> expected(m * w.rows), actual(m * w.rows), reconstructed(w.cols);
    CHECK(matmul(w, q, expected, m, Backend::Scalar));
    for (Backend mode : modes) {
        actual.assign(actual.size(), -999);
        CHECK(matmul(w, q, actual, m, mode) == available(mode));
        if (available(mode)) CHECK(actual == expected);
    }
#if defined(IQ1M_TEST_VNNI_MODEL)
    if (available(Backend::AVX2)) {
        actual.assign(actual.size(), -999);
        vnni_model(w, q.data(), actual.data(), m);
        CHECK(actual == expected);
    }
#endif
    for (std::size_t t = 0; t < m; ++t) {
        for (std::size_t i = 0; i < w.cols; ++i) {
            const auto& block = q[(t * w.cols + i) / QK_K];
            reconstructed[i] = block.qs[i % QK_K] * block.d;
        }
        auto result = std::span(actual).subspan(t * w.rows, w.rows);
        CHECK(gemv_fp32(w, reconstructed, result));
        for (std::size_t r = 0; r < w.rows; ++r) {
            const float ref = expected[t * w.rows + r];
            CHECK(std::fabs(ref - result[r]) <= 3e-6f * (1 + std::fabs(ref)));
        }
    }
}

void test_matmul() {
    Matrix weights(19, 768, 112);
    for (std::size_t m = 1; m <= 8; ++m) {
        auto x = activations(m * weights.view.cols);
        std::vector<BlockQ8K> q(x.size() / QK_K);
        CHECK(quantize_q8k(x, q));
        check_matmul(weights.view, q, m);
    }
    // Maximal unsigned weights, maximal scales and both int8 extremes.
    // Exercise every codebook index in both sign positions as well.
    std::vector<BlockIQ1M> rows(129);
    for (unsigned r = 0; r < rows.size(); ++r) {
        BlockCodes c{};
        c.scale_f16 = 0x3c00;
        c.scales.fill(7);
        for (unsigned j = 0; j < 32; ++j)
            c.indices[j] = static_cast<std::uint16_t>(r == 128 ? 2047 : (r % 64) * 32 + j);
        c.negative_delta = (r >= 64 && r < 128) ? 0xffffffffu : 0u;
        CHECK(pack_block(c, rows[r]));
    }
    const MatrixView matrix{std::as_bytes(std::span(rows)), rows.size(), QK_K, sizeof(BlockIQ1M)};
    std::vector<BlockQ8K> q(2);
    for (int t = 0; t < 2; ++t) {
        q[t].d = 1;
        const int value = t == 0 ? -128 : 127;
        for (auto& v : q[t].qs) v = static_cast<std::int8_t>(value);
        for (auto& v : q[t].bsums) v = static_cast<std::int16_t>(16 * value);
    }
    check_matmul(matrix, q, 2);
}

std::vector<float> reference_token(const ExpertView& e, std::span<const float> x) {
    const auto h = e.gate.cols;
    const auto i = e.gate.rows;
    std::vector<float> gate(i), up(i), y(h);
    std::vector<BlockQ8K> input(h / QK_K), intermediate(i / QK_K);
    CHECK(quantize_q8k(x, input));
    CHECK(matmul(e.gate, input, gate, 1, Backend::Scalar));
    CHECK(matmul(e.up, input, up, 1, Backend::Scalar));
    for (std::size_t j = 0; j < i; ++j)
        gate[j] = gate[j] / (1.0f + std::exp(-gate[j])) * up[j];
    CHECK(quantize_q8k(gate, intermediate));
    CHECK(matmul(e.down, intermediate, y, 1, Backend::Scalar));
    return y;
}

void test_expert() {
    for (std::size_t h : {256, 512}) {
        const std::size_t i = 768 - h;
        Matrix gate(i, h, 110), up(i, h, 220), down(h, i, 330);
        const ExpertView expert{gate.view, up.view, down.view};
        CHECK(expert.valid());
        const auto x = activations(8 * h);
        std::vector<float> reference;
        for (std::size_t m = 1; m <= 8; ++m) {
            auto single = reference_token(expert, std::span(x).subspan((m - 1) * h, h));
            reference.insert(reference.end(), single.begin(), single.end());
            const auto n = scratch_bytes(expert, m);
            std::vector<std::byte> buffer(n + 2, std::byte{0x5a});
            std::vector<float> y(m * h);
            for (auto mode : modes) {
                std::fill(y.begin(), y.end(), 0);
                const auto scratch = std::span(buffer).subspan(1, n);
                CHECK(forward(expert, std::span(x).first(m * h), y, m, scratch, mode)
                      == available(mode));
                if (available(mode)) CHECK(y == reference);
                CHECK(buffer.front() == std::byte{0x5a} && buffer.back() == std::byte{0x5a});
            }
        }
    }
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    std::printf("Available backends: Scalar%s%s\n",
                available(Backend::AVX2) ? " AVX2" : "",
                available(Backend::AVXVNNI) ? " AVX-VNNI" : "");
    const std::string_view suite(argv[1]);
    if (suite == "format") {
        test_grid();
        test_layout();
        test_quantizers();
    } else if (suite == "views") test_views();
    else if (suite == "matmul") test_matmul();
    else if (suite == "expert") test_expert();
    else return 2;
}
