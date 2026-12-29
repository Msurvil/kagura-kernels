// SPDX-License-Identifier: MIT
#include <avx_iq2s_moe/iq2s.hpp>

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

#if defined(IQ2S_TEST_VNNI_MODEL)
bool test_vnni_model();
#endif

namespace {
using namespace iq2s;
using Bytes = std::vector<std::byte>;
using Floats = std::vector<float>;

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "check failed at line %d: %s\n", __LINE__, #expr); \
    std::exit(1); } } while (false)

constexpr auto largest = std::numeric_limits<std::size_t>::max();
constexpr auto inf = std::numeric_limits<float>::infinity();
constexpr auto nan_value = std::numeric_limits<float>::quiet_NaN();

static_assert(sizeof(BlockIQ2S) == 82 && QK_K == 256);
static_assert(iq2s_grid.size() == 1024 && iq2s_grid[1] == 0x080808080808082bULL);

float sample(std::mt19937& rng) {
    return static_cast<float>(static_cast<int>(rng() % 20001) - 10000) / 10000;
}

double relative_error(std::span<const float> actual, std::span<const float> reference) {
    CHECK(actual.size() == reference.size());
    double err = 0, norm = 0;
    for (std::size_t j = 0; j < actual.size(); ++j) {
        const double delta = static_cast<double>(actual[j]) - reference[j];
        err += delta * delta;
        norm += static_cast<double>(reference[j]) * reference[j];
    }
    CHECK(norm > 0);
    return std::sqrt(err / norm);
}

void test_format() {
    std::uint64_t hash = 14695981039346656037ULL, previous = 0;
    for (auto word : iq2s_grid) {
        CHECK(word > previous);
        previous = word;
        for (unsigned j = 0; j < 8; ++j) {
            const auto mag = (word >> (8 * j)) & 255;
            CHECK(mag == 8 || mag == 25 || mag == 43);
            hash = (hash ^ mag) * 1099511628211ULL;
        }
    }
    CHECK(hash == 0x123edd38a3b62b90ULL);

    for (unsigned i = 0; i < 65536; ++i) {
        const float v = fp16_to_fp32(static_cast<std::uint16_t>(i));
        if ((i & 0x7fff) > 0x7c00) CHECK(std::isnan(v));
        else CHECK(fp32_to_fp16(v) == i);
    }
    CHECK(fp16_to_fp32(1) == 0x1p-24f && fp16_to_fp32(0x7bff) == 65504.0f);
    CHECK(fp32_to_fp16(0x1p-25f) == 0 && fp32_to_fp16(0x1.8p-24f) == 2);
    CHECK(fp32_to_fp16(1.0f + 0x1p-11f) == 0x3c00);
    CHECK(fp32_to_fp16(65520.0f) == 0x7c00 && fp32_to_fp16(-inf) == 0xfc00);

    IQ2SCodes codes{};
    codes.d = 0x3c00;
    for (unsigned i = 0; i < 32; ++i) {
        codes.indices[i] = static_cast<std::uint16_t>(256 * (i % 4) + i);
        codes.signs[i] = static_cast<std::uint8_t>(255 - i);
        codes.scales[i % 16] = static_cast<std::uint8_t>(i % 16);
    }
    BlockIQ2S b{};
    CHECK(pack(codes, b));
    CHECK(b.d == 0x3c00);
    for (unsigned i = 0; i < 32; ++i) {
        CHECK(b.qs[i] == i && b.qs[32 + i] == 255 - i);
        CHECK(b.qh[i / 4] == 0xe4 && b.scales[i / 4] == (i / 4) * 34 + 16);
    }
    codes.indices[31] = 1024;
    CHECK(!pack(codes, b));
    codes.indices[31] = 1023;
    codes.scales[15] = 16;
    CHECK(!pack(codes, b));

    // Hand-built wire image with a different grid, sign and scale in each group.
    b = {};
    b.d = 0x4000;
    b.qs[0] = 1;
    b.qs[1] = 2;
    b.qs[2] = 255;
    b.qh[0] = 0x30;
    b.qs[32] = 0x81;
    b.qs[34] = 0x02;
    b.scales[0] = 0xf0;
    std::array<float, QK_K> values{};
    dequantize(b, values);
    CHECK(values[0] == -10.75f && values[1] == 2 && values[7] == -2);
    CHECK(values[8] == 6.25f && values[9] == 6.25f && values[10] == 2);
    CHECK(values[16] == 333.25f && values[17] == -333.25f && values[31] == 62);
    CHECK(values[32] == 2 && values.back() == 2);
    // Exercise all 10-bit indexes independently of the packer.
    for (unsigned page = 0; page < 32; ++page) {
        b = {};
        b.d = 0x4800;
        for (unsigned g = 0; g < 32; ++g) {
            b.qs[g] = static_cast<std::uint8_t>(32 * page + g);
            b.qh[g / 4] = static_cast<std::uint8_t>((page / 8) * 0x55);
        }
        dequantize(b, values);
        for (unsigned i = 0; i < QK_K; ++i) {
            const auto word = iq2s_grid[32 * page + i / 8];
            CHECK(values[i] == static_cast<float>((word >> (i % 8 * 8)) & 255));
        }
    }
}

void test_quantizers() {
    std::mt19937 rng(152);
    std::array<float, QK_K> x{}, restored{};
    BlockIQ2S b{};
    BlockQ8K q[1]{};
    CHECK(quantize_iq2s(x, b) && b.d == 0);
    CHECK(quantize_q8_k(x, q) && q[0].d == 0);
    double worst = 0;
    for (unsigned trial = 0; trial < 12; ++trial) {
        for (float& value : x) {
            value = sample(rng);
            if (trial % 2) value += sample(rng) + sample(rng);
        }
        CHECK(quantize_iq2s(x, b));
        dequantize(b, restored);
        const double err = relative_error(restored, x);
        CHECK(err < 0.33);
        worst = std::max(worst, err);
        CHECK(quantize_q8_k(x, q));
        for (unsigned s = 0; s < 16; ++s) {
            int sum = 0;
            for (unsigned j = 16 * s; j < 16 * s + 16; ++j) {
                sum += q[0].qs[j];
                restored[j] = q[0].d * q[0].qs[j];
                CHECK(std::abs(restored[j] - x[j]) <= 0.5001f * q[0].d);
            }
            CHECK(q[0].bsums[s] == sum);
        }
        CHECK(relative_error(restored, x) < 0.01);
    }
    std::printf("Worst IQ2_S relative L2 over 12 blocks %.6f\n", worst);
    x.fill(-2.0f);
    CHECK(quantize_iq2s(x, b));
    dequantize(b, restored);
    CHECK(relative_error(restored, x) < 0.001);
    x.fill(0x1p-24f);
    CHECK(quantize_iq2s(x, b));
    dequantize(b, restored);
    CHECK(restored == x);
    x.fill(std::numeric_limits<float>::denorm_min());
    CHECK(quantize_q8_k(x, q) && q[0].d > 0 && q[0].qs[0] == 1);
    x.fill(std::numeric_limits<float>::max());
    CHECK(!quantize_iq2s(x, b));
    CHECK(quantize_q8_k(x, q) && q[0].qs[0] == 127);
    x[0] = nan_value;
    CHECK(!quantize_iq2s(x, b) && !quantize_q8_k(x, q));
    x[0] = -inf;
    CHECK(!quantize_iq2s(x, b) && !quantize_q8_k(x, q));
    CHECK(!quantize_q8_k({}, q) && !quantize_q8_k(x, {}));
    CHECK(!quantize_q8_k(std::span(x).first(255), q));
}

struct Matrix {
    std::size_t rows, cols, stride;
    Bytes bytes;

    Matrix(std::size_t r, std::size_t c, std::mt19937& rng, std::size_t padding = 3)
        : rows(r), cols(c), stride(c / QK_K * 82 + padding), bytes(1 + r * stride - padding) {
        for (std::size_t row = 0; row < rows; ++row) {
            for (std::size_t b = 0; b < cols / QK_K; ++b) {
                BlockIQ2S block;
                block.d = fp32_to_fp16(0.0006f * sample(rng));
                for (auto& v : block.qs) v = static_cast<std::uint8_t>(rng());
                for (auto& v : block.qh) v = static_cast<std::uint8_t>(rng());
                for (auto& v : block.scales) v = static_cast<std::uint8_t>(rng());
                std::memcpy(bytes.data() + 1 + row * stride + b * 82, &block, 82);
            }
        }
    }
    MatrixView view() const {
        return {std::span(bytes).subspan(1), rows, cols, stride};
    }
};

struct Expert {
    Matrix gate, up, down;

    Expert(std::size_t h, std::size_t i, std::mt19937& rng)
        : gate(i, h, rng), up(i, h, rng, 5), down(h, i, rng, 0) {}
    ExpertView view() const { return {gate.view(), up.view(), down.view()}; }
};

void test_validation() {
    std::mt19937 rng(10);
    Expert owner(512, 256, rng);
    const ExpertView e = owner.view();
    CHECK(e.valid());
    const auto invalid = [](const ExpertView& v) {
        CHECK(!v.valid() && scratch_bytes(v, 1) == 0);
    };
    auto bad = e;
    bad.gate.bytes = {};
    invalid(bad);
    bad = e;
    bad.up.bytes = bad.up.bytes.first(bad.up.bytes.size() - 1);
    invalid(bad);
    bad = e;
    bad.down.row_stride_bytes = 81;
    invalid(bad);
    bad = e;
    bad.gate.row_stride_bytes = largest;
    invalid(bad);
    bad = e;
    bad.gate.rows = largest;
    invalid(bad);
    bad = e;
    bad.gate.cols = largest - 255;
    invalid(bad);
    bad = e;
    bad.down.rows = 0;
    invalid(bad);
    bad = e;
    bad.gate.cols = 0;
    invalid(bad);
    bad = e;
    bad.up.cols = 511;
    invalid(bad);
    bad = e;
    bad.gate.rows--;
    CHECK(bad.gate.valid());
    invalid(bad);
    bad = e;
    bad.down = e.up;
    invalid(bad);
    CHECK(!scratch_bytes(e, 0) && !scratch_bytes(e, 9) && !scratch_bytes(e, largest));
    Floats x(512), y(512);
    Bytes scratch(scratch_bytes(e, 1));
    BlockQ8K q[2]{};
    CHECK(!gemv(e.gate, 0, q, y) && !gemv(e.gate, 9, q, y));
    CHECK(!gemv(e.gate, 1, {}, y) && !gemv(e.gate, 1, q, {}));
    CHECK(!gemv_f32(e.gate, 1, {}, y) && !gemv_f32(e.gate, 1, x, {}));
    CHECK(!gemv_f32(e.gate, 0, x, y));
    CHECK(!forward(e, 0, x, y, scratch) && !forward(e, 9, x, y, scratch));
    CHECK(!forward(bad, 1, x, y, scratch));
    CHECK(!forward(e, 1, x, y, std::span(scratch).subspan(1)));
    CHECK(!forward(e, 1, x, {}, scratch) && !forward(e, 1, {}, y, scratch));
    for (Backend be : {Backend::AVX2, Backend::AVX_VNNI, static_cast<Backend>(47)}) {
        if (available(be)) continue;
        CHECK(!gemv(e.gate, 1, q, y, be) && !forward(e, 1, x, y, scratch, be));
    }
    CHECK(available(Backend::Scalar) && available(Backend::Auto) && available(best_backend()));
    CHECK(best_backend() == (available(Backend::AVX_VNNI) ? Backend::AVX_VNNI :
                             available(Backend::AVX2) ? Backend::AVX2 : Backend::Scalar));
    x[3] = inf;
    CHECK(!forward(e, 1, x, y, scratch));
}

void test_oracle() {
    std::mt19937 rng(153);
    constexpr std::size_t m = 5, h = 512, i = 256;
    const Expert owner(h, i, rng);
    const auto e = owner.view();
    Floats inputs(m * h), gate(m * i), up(m * i), ref(m * h), actual(m * h);
    for (auto& v : inputs) v = sample(rng);
    CHECK(gemv_f32(e.gate, m, inputs, gate) && gemv_f32(e.up, m, inputs, up));
    for (std::size_t j = 0; j < gate.size(); ++j) {
        gate[j] = (gate[j] / (1.0f + std::exp(-gate[j]))) * up[j];
    }
    CHECK(gemv_f32(e.down, m, gate, ref));
    Bytes scratch(scratch_bytes(e, m));
    CHECK(forward(e, m, inputs, actual, scratch));
    const auto err = relative_error(actual, ref);
    std::printf("Full expert vs FP32 relative L2 %.6f\n", err);
    CHECK(err < 0.03);

    BlockIQ2S w{};
    w.d = fp32_to_fp16(1.0f);
    w.qs[32] = 1;
    MatrixView mat{std::as_bytes(std::span(&w, 1)), 1, 256};
    Floats x(256, 1.0f);
    CHECK(gemv_f32(mat, 1, x, actual) && actual[0] == 254);
    w.qs[32] = 0; // same non-owning view must observe the change
    CHECK(gemv_f32(mat, 1, x, actual) && actual[0] == 256);
}

void test_kernel(Backend be) {
    std::mt19937 rng(912);
    const Matrix owner(37, 768, rng);
    const auto matrix = owner.view();
    const Expert wide(512, 256, rng), tall(256, 512, rng);
    for (std::size_t m = 1; m <= max_tokens; ++m) {
        std::vector<BlockQ8K> q(3 * m);
        Floats x(matrix.cols * m), ref(matrix.rows * m), actual(ref.size()), oracle(ref.size());
        for (auto& block : q) {
            block.d = fp16_to_fp32(0x2000) * (rng() % 2 ? 1 : -1);
            for (auto& v : block.qs) v = static_cast<std::int8_t>(rng());
            block.qs[0] = -128;
        }
        for (std::size_t j = 0; j < x.size(); ++j) {
            x[j] = q[j / QK_K].d * q[j / QK_K].qs[j % QK_K];
        }
        CHECK(gemv(matrix, m, q, ref, Backend::Scalar));
        CHECK(gemv(matrix, m, q, actual, be));
        CHECK(ref == actual);
        CHECK(gemv_f32(matrix, m, x, oracle));
        CHECK(relative_error(actual, oracle) < 2e-6);

        const auto e = (m % 2 ? wide : tall).view();
        x.resize(m * e.gate.cols);
        ref.resize(x.size());
        actual.resize(x.size());
        const auto required = scratch_bytes(e, m);
        Bytes storage(required + 2, std::byte{0x97});
        auto scratch = std::span(storage).subspan(1, required);
        CHECK(forward(e, m, x, ref, scratch, Backend::Scalar));
        CHECK(forward(e, m, x, actual, scratch, be));
        CHECK(actual == ref);
        CHECK(forward(e, m, x, x, scratch));
        CHECK(x == ref);
        CHECK(storage[0] == std::byte{0x97} && storage.back() == std::byte{0x97});
    }

    // Largest possible signed dot checks both saturation and sign handling.
    BlockIQ2S w{};
    w.d = 0x4800;
    std::fill_n(w.qs, 32, 255);
    std::fill_n(w.qh, 8, 255);
    std::fill_n(w.scales, 8, 255);
    MatrixView mat{std::as_bytes(std::span(&w, 1)), 1, 256};
    BlockQ8K q{};
    q.d = 1;
    std::fill_n(q.qs, 256, -128);
    float out[1]{};
    CHECK(gemv(mat, 1, {&q, 1}, out, be) && out[0] == -128 * 256 * 43 * 31);
    std::fill_n(w.qs + 32, 32, 255);
    CHECK(gemv(mat, 1, {&q, 1}, out, be) && out[0] == 128 * 256 * 43 * 31);
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 2) return 1;
    const std::string_view name = argv[1];
#if defined(IQ2S_TEST_VNNI_MODEL)
    if (name == "vnni_model") {
        if (!available(Backend::AVX2)) return 77;
        CHECK(test_vnni_model());
        return 0;
    }
#endif
    if (name == "format") test_format();
    else if (name == "validation") test_validation();
    else if (name == "oracle") {
        test_quantizers();
        test_oracle();
    } else {
        Backend be;
        if (name == "scalar") be = Backend::Scalar;
        else if (name == "avx2") be = Backend::AVX2;
        else if (name == "avx_vnni") be = Backend::AVX_VNNI;
        else return 1;
        if (!available(be)) {
            std::puts("Requested backend unavailable on this build or CPU");
            return 77;
        }
        test_kernel(be);
    }
}
