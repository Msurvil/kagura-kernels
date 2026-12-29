// SPDX-License-Identifier: MIT
#include <iq3s/iq3s.hpp>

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

#ifdef IQ3S_TEST_VNNI_LANES
void check_vnni_lanes(iq3s::MatrixView, const iq3s::BlockQ8K*, std::size_t, float*) noexcept;
#endif

namespace {
using namespace iq3s;

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "Line %d failed: %s\n", __LINE__, #expr); std::exit(1); \
} } while (false)

constexpr std::array backends{Backend::Scalar, Backend::AVX2, Backend::AVXVNNI, Backend::Auto};
static_assert(sizeof(BlockIQ3S) == 110 && QK_K == 256);
static_assert(iq3s_grid.size() == 512 && iq3s_grid[256] == 0x05090507u);

void test_grid() {
    std::uint32_t previous = 0;
    std::uint64_t hash = 14695981039346656037ULL;
    for (auto entry : iq3s_grid) {
        CHECK(entry > previous);
        previous = entry;
        for (int c = 0; c < 4; ++c) {
            const auto v = (entry >> (c * 8)) & 255u;
            CHECK(v <= 15 && (v & 1));
            hash = (hash ^ v) * 1099511628211ULL;
        }
    }
    CHECK(hash == 0xfa37020c25b44829ULL);

    // Independently specified bytes exercise both nibbles and every high bit.
    BlockIQ3S w{};
    w.d = 0x3800;
    w.qs[1] = 1;
    w.qs[2] = w.qs[3] = 255;
    w.qh[0] = 0xa5;
    w.signs[0] = 0x96;
    w.scales[0] = 0xd2;
    float decoded[256];
    dequantize(w, decoded);
    constexpr int first[] = {7,-5,-9,5,-3,1,1,-1,1,1,15,15,1,5,9,5};
    for (int j = 0; j < 16; ++j) CHECK(decoded[j] == 2.5f * static_cast<float>(first[j]));
    CHECK(decoded[32] == 13.5f && decoded[63] == 13.5f && decoded[64] == 0.5f);

    Codes codes{};
    for (int b = 0; b < 8; ++b) {
        for (int j = 0; j < 64; ++j) {
            codes.indices[j] = static_cast<std::uint16_t>(((b * 64 + j) * 197) % 512);
        }
        for (int j = 0; j < 32; ++j) codes.signs[j] = static_cast<std::uint8_t>(j * 39 + b);
        for (int g = 0; g < 8; ++g) codes.scales[g] = static_cast<std::uint8_t>(g * 2 + 1);
        CHECK(pack_block(0x3c00, codes, w) == Status::Ok);
        CHECK(w.scales[0] == 0x31 && w.scales[3] == 0xfd);
        dequantize(w, decoded);
        for (int j = 0; j < 256; ++j) {
            const int index = codes.indices[j / 4];
            CHECK(w.qs[j / 4] == index % 256);
            CHECK(((w.qh[j / 32] >> (j / 4 % 8)) & 1) == index / 256);
            const auto v = (iq3s_grid[static_cast<std::size_t>(index)] >> (8 * (j % 4))) & 255;
            const int sign = (codes.signs[j / 8] >> (j % 8)) & 1 ? -1 : 1;
            CHECK(decoded[j] == static_cast<float>(sign * static_cast<int>(v) * (3 + 4 * (j / 32))));
        }
    }
    codes.indices[63] = 512;
    CHECK(pack_block(0, codes, w) == Status::InvalidArgument);
    codes.indices[63] = 0;
    codes.scales[7] = 16;
    CHECK(pack_block(0, codes, w) == Status::InvalidArgument);
}

void test_half() {
    for (unsigned i = 0; i < 65536; ++i) {
        const auto h = static_cast<std::uint16_t>(i);
        const float f = fp16_to_fp32(h);
        if ((h & 32767) > 0x7c00) CHECK(std::isnan(f));
        else CHECK(fp32_to_fp16(f) == h);
    }
    CHECK(fp32_to_fp16(1.0f + 0x1p-11f) == 0x3c00);
    CHECK(fp32_to_fp16(1.0f + 3 * 0x1p-11f) == 0x3c02);
    CHECK(fp32_to_fp16(0x1p-25f) == 0);
    CHECK(fp32_to_fp16(-65520.f) == 0xfc00);
}

void test_quantizers() {
    std::mt19937 rng(117);
    std::normal_distribution<float> normal;
    std::array<float, QK_K * 16> src{};
    for (auto& x : src) x = normal(rng);
    BlockIQ3S w[16];
    BlockQ8K q[16];
    CHECK(quantize_iq3s(src, w) == Status::Ok);
    CHECK(quantize_q8k(src, q) == Status::Ok);
    double energy = 0, err3 = 0, err8 = 0;
    for (int b = 0; b < 16; ++b) {
        float decoded[256];
        dequantize(w[b], decoded);
        for (int g = 0; g < 16; ++g) {
            int sum = 0;
            for (int k = 0; k < 16; ++k) {
                const int j = g * 16 + k;
                const double v = src.data()[b * 256 + j];
                const double e3 = decoded[j] - v, e8 = q[b].qs[j] * q[b].d - v;
                energy += v * v;
                err3 += e3 * e3;
                err8 += e8 * e8;
                CHECK(std::abs(e8) <= std::abs(q[b].d) * 0.501);
                sum += q[b].qs[j];
            }
            CHECK(sum == q[b].bsums[g]);
        }
    }
    std::printf("Relative L2: IQ3_S %.6f, Q8_K %.6f\n", std::sqrt(err3 / energy), std::sqrt(err8 / energy));
    CHECK(std::sqrt(err3 / energy) < 0.18);
    CHECK(std::sqrt(err8 / energy) < 0.009);

    src.fill(0);
    CHECK(quantize_iq3s(src, w) == Status::Ok && w[15].d == 0);
    CHECK(quantize_q8k(src, q) == Status::Ok && q[15].d == 0 && q[0].bsums[0] == 0);
    src[0] = 127;
    src[1] = -127;
    CHECK(quantize_q8k(src, q) == Status::Ok);
    CHECK(q[0].d == -1 && q[0].qs[0] == -127 && q[0].qs[1] == 127);
    src[0] = std::numeric_limits<float>::quiet_NaN();
    CHECK(quantize_iq3s(src, w) == Status::OutOfRange);
    CHECK(quantize_q8k(src, q) == Status::OutOfRange);
    CHECK(quantize_q8k(std::span(src).first(255), q) == Status::InvalidArgument);
    CHECK(quantize_iq3s(src, {}) == Status::InvalidArgument);
    CHECK(quantize_q8k(src, {}) == Status::InvalidArgument);
}

struct Matrix {
    std::vector<std::byte> data;
    MatrixView view;

    Matrix(std::size_t rows, std::size_t cols, std::size_t pad, std::mt19937& rng)
        : data(1 + rows * (cols / QK_K * sizeof(BlockIQ3S) + pad) - pad),
          view{std::span(data).subspan(1), rows, cols, cols / QK_K * sizeof(BlockIQ3S) + pad} {
        for (auto& byte : data) byte = static_cast<std::byte>(rng() & 255);
        for (std::size_t r = 0; r < rows; ++r) {
            for (std::size_t b = 0; b < cols / QK_K; ++b) {
                const auto d = static_cast<std::uint16_t>(0x0900 + rng() % 1024);
                std::memcpy(data.data() + 1 + r * view.stride_bytes + b * sizeof(BlockIQ3S), &d, 2);
            }
        }
        CHECK(view.valid());
    }
};

void test_views() {
    std::mt19937 rng(729);
    Matrix gate(512, 256, 3, rng), up(512, 256, 0, rng), down(256, 512, 1, rng);
    ExpertView e{gate.view, up.view, down.view};
    CHECK(e.valid() && !ExpertView{}.valid());
    CHECK(scratch_bytes(e, 0) == 0 && scratch_bytes(e, 9) == 0);
    for (int i = 0; i < 9; ++i) {
        auto bad = e;
        switch (i) {
        case 0: bad.gate.rows = 0; break;
        case 1: bad.up.cols = 255; break;
        case 2: bad.gate.stride_bytes = 109; break;
        case 3: bad.down.bytes = bad.down.bytes.first(bad.down.bytes.size() - 1); break;
        case 4: bad.down.rows = 255; break;
        case 5: bad.up.rows = 511; break;
        case 6: bad.down.stride_bytes = std::numeric_limits<std::size_t>::max(); break;
        case 7: bad.up.rows = std::numeric_limits<std::size_t>::max(); break;
        case 8: bad.down.cols = 0; break;
        }
        CHECK(!bad.valid() && scratch_bytes(bad, 1) == 0);
        CHECK(forward(bad, {}, 1, {}, {}) == Status::InvalidArgument);
    }
    std::vector<float> x(256), y(256, 42);
    std::vector<std::byte> scratch(scratch_bytes(e, 1));
    CHECK(forward(e, x, 1, y, std::span(scratch).subspan(1)) == Status::InsufficientScratch);
    CHECK(forward(e, x, 0, y, scratch) == Status::InvalidArgument);
    CHECK(forward(e, x, 9, y, scratch) == Status::InvalidArgument);
    CHECK(forward(e, {}, 1, y, scratch) == Status::InvalidArgument);
    CHECK(forward(e, x, 1, {}, scratch) == Status::InvalidArgument);
    CHECK(forward(e, x, 1, y, scratch, static_cast<Backend>(99)) == Status::UnsupportedBackend);
    CHECK(y[0] == 42);
    CHECK(gemm(gate.view, {}, 1, y) == Status::InvalidArgument);
    CHECK(gemm(gate.view, {}, 0, y) == Status::InvalidArgument);
    CHECK(gemv_reference(gate.view, x, y) == Status::InvalidArgument);
    CHECK(available(Backend::Auto) && available(Backend::Scalar));
    CHECK(best_backend() == (available(Backend::AVXVNNI) ? Backend::AVXVNNI :
                             available(Backend::AVX2) ? Backend::AVX2 : Backend::Scalar));
    CHECK(forward(e, x, 1, y, scratch) == Status::Ok);
    for (auto v : y) CHECK(v == 0);
}

void test_kernels() {
    std::mt19937 rng(31);
    constexpr std::size_t rows = 13, cols = 768;
    Matrix w(rows, cols, 7, rng);
    std::vector<float> x(8 * cols);
    for (auto& v : x) v = std::uniform_real_distribution<float>(-1, 1)(rng);
    std::vector<BlockQ8K> q(8 * cols / QK_K);
    CHECK(quantize_q8k(x, q) == Status::Ok);
    // An external block can contain -128, even though our encoder uses +/-127.
    q[0].d = 0.01f;
    for (auto& v : q[0].qs) v = -128;
    for (auto& v : q[0].bsums) v = -2048;
    for (std::size_t j = 0; j < x.size(); ++j) x[j] = q[j / QK_K].d * q[j / QK_K].qs[j % QK_K];

    std::vector<float> reference(8 * rows);
    for (std::size_t t = 0; t < 8; ++t) {
        CHECK(gemv_reference(w.view, std::span(x).subspan(t * cols, cols),
                             std::span(reference).subspan(t * rows, rows)) == Status::Ok);
    }
    for (std::size_t m = 1; m <= 8; ++m) {
        std::vector<float> scalar(m * rows), y(m * rows);
        CHECK(gemm(w.view, q, m, scalar, Backend::Scalar) == Status::Ok);
        for (std::size_t j = 0; j < y.size(); ++j) CHECK(std::abs(scalar[j] - reference[j]) < 1e-5f);
#ifdef IQ3S_TEST_VNNI_LANES
        if (available(Backend::AVX2)) {
            check_vnni_lanes(w.view, q.data(), m, y.data());
            for (std::size_t j = 0; j < y.size(); ++j) CHECK(std::abs(scalar[j] - y[j]) < 1e-6f);
        }
#endif
        for (const auto backend : backends) {
            const auto s = gemm(w.view, q, m, y, backend);
            if (!available(backend)) {
                CHECK(s == Status::UnsupportedBackend);
                continue;
            }
            CHECK(s == Status::Ok);
            for (std::size_t j = 0; j < y.size(); ++j) CHECK(std::abs(scalar[j] - y[j]) < 1e-6f);
        }
    }
    BlockIQ3S extreme{};
    std::memset(&extreme, 255, sizeof(extreme));
    extreme.d = 0x3c00;
    const MatrixView single{std::as_bytes(std::span(&extreme, 1)), 1, 256, 110};
    q[0].d = 1;
    for (const auto backend : backends) {
        if (!available(backend)) continue;
        float result[1];
        CHECK(gemm(single, q, 1, result, backend) == Status::Ok);
        CHECK(result[0] == 64 * (1 + 1 + 15 + 15) * 128 * 31);
    }
}

void test_forward(std::size_t h, std::size_t i) {
    std::mt19937 rng(540);
    Matrix gate(i, h, 0, rng), up(i, h, 5, rng), down(h, i, 3, rng);
    const ExpertView expert{gate.view, up.view, down.view};
    for (std::size_t m = 1; m <= 8; ++m) {
        std::vector<float> x(m * h), expected(m * h), out(m * h), g(m * i), u(m * i);
        std::vector<BlockQ8K> q(m * std::max(h, i) / QK_K);
        for (auto& v : x) v = std::uniform_real_distribution<float>(-1, 1)(rng);

        CHECK(quantize_q8k(x, q) == Status::Ok);
        CHECK(gemm(expert.gate, q, m, g, Backend::Scalar) == Status::Ok);
        CHECK(gemm(expert.up, q, m, u, Backend::Scalar) == Status::Ok);
        for (std::size_t j = 0; j < g.size(); ++j) g[j] = (g[j] / (1.f + std::exp(-g[j]))) * u[j];
        CHECK(quantize_q8k(g, q) == Status::Ok);
        CHECK(gemm(expert.down, q, m, expected, Backend::Scalar) == Status::Ok);

        std::vector<std::byte> storage(scratch_bytes(expert, m) + 2, std::byte{0x5a});
        auto scratch = std::span(storage).subspan(1, storage.size() - 2);
        for (auto backend : backends) {
            if (!available(backend)) {
                CHECK(forward(expert, x, m, out, scratch, backend) == Status::UnsupportedBackend);
                continue;
            }
            out = x;
            CHECK(forward(expert, out, m, out, scratch, backend) == Status::Ok);
            CHECK(storage.front() == std::byte{0x5a} && storage.back() == std::byte{0x5a});
            for (std::size_t j = 0; j < out.size(); ++j) CHECK(std::abs(out[j] - expected[j]) < 1e-6f);
        }
    }
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 2) return 1;
    std::printf("Auto: %s\n", iq3s::backend_name(iq3s::best_backend()));
    const std::string_view group(argv[1]);
    if (group == "format") {
        test_grid();
        test_half();
        test_quantizers();
    } else if (group == "views") test_views();
    else if (group == "kernels") test_kernels();
    else if (group == "forward") {
        test_forward(512, 256);
        test_forward(256, 512);
    } else return 1;
}
