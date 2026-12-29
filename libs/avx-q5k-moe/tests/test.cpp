// SPDX-License-Identifier: MIT
#include <q5k/q5k.hpp>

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
using namespace q5k;

#define CHECK(expr) do { if (!(expr)) fail(#expr, __LINE__); } while (false)
[[noreturn]] void fail(const char* expression, int line) {
    std::fprintf(stderr, "Check failed at line %d: %s\n", line, expression);
    std::exit(EXIT_FAILURE);
}

static_assert(QK_K == 256 && sizeof(BlockQ5K) == 176);
static_assert(sizeof(BlockQ8K) == 292);
static_assert(std::is_trivially_copyable_v<ExpertView>);

void format() {
    CHECK(float_to_fp16(1.0f) == 0x3c00);
    CHECK(float_to_fp16(1.0f + 0x1p-11f) == 0x3c00);
    CHECK(float_to_fp16(1.0f + 3 * 0x1p-11f) == 0x3c02);
    CHECK(float_to_fp16(0x1p-25f) == 0);
    CHECK(float_to_fp16(65520.0f) == 0x7c00);
    CHECK(fp16_to_float(1) == 0x1p-24f);
    CHECK(std::signbit(fp16_to_float(0x8000)));
    for (unsigned i = 0; i < 65536; ++i) {
        const auto bits = static_cast<std::uint16_t>(i);
        const float x = fp16_to_float(bits);
        if ((bits & 0x7fff) > 0x7c00) CHECK(std::isnan(x));
        else CHECK(float_to_fp16(x) == bits);
    }

    Q5KCodes c{0x3800, 0x3400, {1, 2, 3, 4, 21, 38, 55, 8},
               {5, 6, 7, 8, 57, 42, 27, 12}, {}};
    for (int g = 0; g < 8; ++g)
        for (int j = 0; j < 32; ++j)
            c.values[g * 32 + j] = static_cast<std::uint8_t>(
                ((j + g) & 15) + 16 * (((j ^ 0xa5) >> g) & 1));
    BlockQ5K w{};
    CHECK(pack_q5k(c, w));
    const std::uint8_t header[] = {
        0, 0x38, 0, 0x34, 0x41, 0x82, 0xc3, 4, 0xc5, 0x86, 0x47, 8, 0x95, 0xa6, 0xb7, 0xc8
    };
    CHECK(std::memcmp(&w, header, sizeof(header)) == 0);
    for (int j = 0; j < 32; ++j) {
        CHECK(w.qh[j] == (j ^ 0xa5));
        for (int pair = 0; pair < 4; ++pair) {
            const int v = j + 2 * pair;
            CHECK(w.qs[32 * pair + j] == (v % 16) + (v + 1) % 16 * 16);
        }
    }
    std::array<float, QK_K> decoded{};
    CHECK(dequantize_q5k({&w, 1}, decoded));
    for (std::size_t j = 0; j < QK_K; ++j)
        CHECK(decoded[j] == 0.5f * c.scales[j / 32] * c.values[j] - 0.25f * c.mins[j / 32]);
    c.scales[7] = 64;
    CHECK(!pack_q5k(c, w));
    c.scales[7] = 63;
    c.mins[1] = 64;
    CHECK(!pack_q5k(c, w));
    c.mins[1] = 1;
    c.values[255] = 32;
    CHECK(!pack_q5k(c, w));
}

double relative_rms(std::span<const float> actual, std::span<const float> ref) {
    CHECK(actual.size() == ref.size());
    double error = 0, norm = 0;
    for (std::size_t j = 0; j < ref.size(); ++j) {
        const double delta = static_cast<double>(actual[j]) - ref[j];
        error += delta * delta;
        norm += static_cast<double>(ref[j]) * ref[j];
    }
    return std::sqrt(error / std::max(norm, 1e-30));
}

float random_value(std::mt19937& rng) {
    return static_cast<float>(rng() >> 8) * 0x1p-23f - 1.0f;
}

void accuracy() {
    std::mt19937 rng(42);
    std::array<float, 4 * QK_K> input{}, decoded{}, restored{};
    std::array<BlockQ5K, 4> w{};
    std::array<BlockQ8K, 4> a{};
    double worst5 = 0, worst8 = 0;
    for (float gain : {0.0f, 0.001f, 1.0f, 256.0f}) {
        for (std::size_t j = 0; j < QK_K; ++j) {
            input[j] = gain * random_value(rng);
            input[QK_K + j] = gain * std::abs(random_value(rng));
            input[2 * QK_K + j] = -gain * std::abs(random_value(rng));
            input[3 * QK_K + j] = (j & 32) ? gain : -gain;
        }
        CHECK(quantize_q5k(input, w));
        CHECK(dequantize_q5k(w, decoded));
        CHECK(quantize_q8k(input, a));
        for (std::size_t b = 0; b < a.size(); ++b) {
            for (std::size_t g = 0; g < 16; ++g) {
                int sum = 0;
                for (std::size_t j = 16 * g; j < 16 * (g + 1); ++j) {
                    sum += a[b].qs[j];
                    restored[b * QK_K + j] = a[b].qs[j] * a[b].d;
                }
                CHECK(sum == a[b].bsums[g]);
            }
        }
        for (std::size_t j = 0; j < input.size(); ++j) {
            CHECK(std::abs(decoded[j] - input[j]) <= 0.04f * gain);
            CHECK(std::abs(restored[j] - input[j]) <= 0.008f * gain);
        }
        worst5 = std::max(worst5, relative_rms(decoded, input));
        worst8 = std::max(worst8, relative_rms(restored, input));
    }
    std::printf("Worst relative RMS error Q5_K %.6f, Q8_K %.6f\n", worst5, worst8);
    CHECK(worst5 < 0.035 && worst8 < 0.007);
    CHECK(!quantize_q5k({input.data(), 255}, w));
    CHECK(!quantize_q8k(input, {a.data(), 3}));
    CHECK(!dequantize_q5k(w, {decoded.data(), decoded.size() - 1}));
    input[0] = std::numeric_limits<float>::infinity();
    CHECK(!quantize_q5k(input, w) && !quantize_q8k(input, a));
    input[0] = std::numeric_limits<float>::quiet_NaN();
    CHECK(!quantize_q5k(input, w) && !quantize_q8k(input, a));
    input.fill(std::numeric_limits<float>::min());
    CHECK(quantize_q8k(input, a));
    CHECK(a[0].d * a[0].qs[0] == input[0]);
}

struct Matrix {
    std::vector<std::byte> storage;
    MatrixView view;

    // Force unaligned block loads and supply no trailing padding on the last row.
    Matrix(std::size_t rows, std::size_t cols, std::mt19937& rng, std::size_t pad = 7) {
        const auto width = cols / QK_K * sizeof(BlockQ5K);
        const auto stride = width + pad;
        storage.resize(1 + (rows - 1) * stride + width, std::byte{0xed});
        view = {std::span(storage).subspan(1), rows, cols, stride};
        std::vector<float> values(cols);
        std::vector<BlockQ5K> blocks(cols / QK_K);
        for (std::size_t r = 0; r < rows; ++r) {
            for (float& x : values) x = random_value(rng) * 0.085f;
            CHECK(quantize_q5k(values, blocks));
            std::memcpy(storage.data() + 1 + stride * r, blocks.data(), width);
        }
        CHECK(view.valid());
    }
};

void views() {
    std::mt19937 rng(8);
    Matrix a(256, 512, rng), b(512, 256, rng);
    const ExpertView e{a.view, a.view, b.view};
    CHECK(e.valid());
    CHECK(!ExpertView{}.valid());
    CHECK(scratch_bytes(e, 0) == 0 && scratch_bytes(e, 9) == 0);
    const auto bytes = scratch_bytes(e, 1);
    std::vector<std::byte> scratch(bytes);
    std::vector<float> x(512), y(512, 1);
    auto reject = [&](ExpertView bad) {
        CHECK(!bad.valid() && !scratch_bytes(bad, 1));
        CHECK(!forward(bad, 1, x, y, scratch));
    };
    auto bad = e;
    bad.up.rows--;
    reject(bad);
    bad = e;
    bad.gate.cols = 511;
    reject(bad);
    bad = e;
    bad.up.row_stride_bytes = 351;
    reject(bad);
    bad = e;
    bad.down.data = b.view.data.first(b.view.data.size() - 1);
    reject(bad);
    bad = e;
    bad.down.rows = 0;
    reject(bad);
    bad = e;
    bad.down = a.view;
    reject(bad);
    bad = e;
    bad.gate.row_stride_bytes = std::numeric_limits<std::size_t>::max();
    reject(bad);
    bad = e;
    bad.up.rows = std::numeric_limits<std::size_t>::max();
    reject(bad);
    CHECK(!forward(e, 0, x, y, scratch));
    CHECK(!forward(e, 9, x, y, scratch));
    CHECK(!forward(e, 1, x, y, std::span(scratch).first(bytes - 1)));
    CHECK(!forward(e, 1, x, std::span(y).first(511), scratch));
    CHECK(!forward(e, 1, std::span(x).first(511), y, scratch));
    CHECK(!forward(e, 1, x, y, scratch, static_cast<Backend>(99)));
    CHECK(!gemv_reference(a.view, std::span(x).first(511), y));
    std::array<BlockQ8K, 2> q{};
    CHECK(!gemv(a.view, 0, q, y));
    CHECK(!gemv(a.view, 9, q, y));
    CHECK(!gemv(a.view, 1, q, std::span(y).first(255)));
    CHECK(!gemv(a.view, 1, std::span(q).first(1), y));
    CHECK(available(Backend::Auto) && available(Backend::Scalar));
    const auto best = available(Backend::AVXVNNI) ? Backend::AVXVNNI :
                      available(Backend::AVX2) ? Backend::AVX2 : Backend::Scalar;
    CHECK(best_backend() == best);
    for (auto backend : {Backend::AVX2, Backend::AVXVNNI}) {
        if (!available(backend)) {
            CHECK(!gemv(a.view, 1, q, y, backend));
            CHECK(!forward(e, 1, x, y, scratch, backend));
        }
    }
    CHECK(std::all_of(y.begin(), y.end(), [](float v) { return v == 1; }));
}

void extreme_dot(Backend backend) {
    Q5KCodes codes{};
    codes.d = codes.dmin = 0x3c00;
    std::fill_n(codes.scales, 8, 63);
    std::fill_n(codes.mins, 8, 63);
    std::fill_n(codes.values, QK_K, 31);
    BlockQ5K block{};
    const MatrixView w{std::as_bytes(std::span(&block, 1)), 1, QK_K, sizeof(block)};
    CHECK(pack_q5k(codes, block));
    std::array<BlockQ8K, 8> a{};
    std::array<float, 8> y{};
    for (auto& x : a) {
        x.d = 1;
        std::fill_n(x.qs, QK_K, -128);
        std::fill_n(x.bsums, 16, -2048);
    }
    CHECK(gemv(w, 8, a, y, backend));
    for (float v : y) CHECK(v == -128.0f * 256 * 63 * 30);
    // Mutating the backing block must be visible through the original view.
    block.d = 0;
    CHECK(gemv(w, 8, a, y, backend));
    for (float v : y) CHECK(v == 128.0f * 256 * 63);
}

void parity(Backend backend, std::size_t h, std::size_t i) {
    std::mt19937 rng(2026);
    Matrix gate(i, h, rng), up(i, h, rng, 11), down(h, i, rng, 3);
    const ExpertView e{gate.view, up.view, down.view};
    CHECK(e.valid());
    for (std::size_t m = 1; m <= max_tokens; ++m) {
        std::vector<float> x(m * h), ref(m * h), scalar(m * h), actual(m * h);
        for (float& v : x) v = random_value(rng);
        std::vector<BlockQ8K> input(m * h / QK_K);
        std::vector<float> gate_ref(m * i), gate_scalar(m * i), gate_out(m * i), u(i);
        CHECK(quantize_q8k(x, input));
        CHECK(gemv(e.gate, m, input, gate_scalar, Backend::Scalar));
        CHECK(gemv(e.gate, m, input, gate_out, backend));
        CHECK(gate_out == gate_scalar);
        std::vector<float> restored(h), dot_ref(i), hidden(i);
        for (std::size_t t = 0; t < m; ++t) {
            // Compare identical decoded inputs first, then measure the extra
            // error introduced by activation quantization in the full expert.
            for (std::size_t j = 0; j < h; ++j) {
                const auto& a = input[(t * h + j) / QK_K];
                restored[j] = a.d * a.qs[j % QK_K];
            }
            CHECK(gemv_reference(e.gate, restored, dot_ref));
            CHECK(relative_rms(std::span(gate_out).subspan(t * i, i), dot_ref) < 1e-5);
            const auto token = std::span(x).subspan(t * h, h);
            auto g = std::span(gate_ref).subspan(t * i, i);
            CHECK(gemv_reference(e.gate, token, g));
            CHECK(gemv_reference(e.up, token, u));
            for (std::size_t j = 0; j < i; ++j)
                hidden[j] = (g[j] / (1 + std::exp(-g[j]))) * u[j];
            CHECK(gemv_reference(e.down, hidden, std::span(ref).subspan(t * h, h)));
        }
        const auto bytes = scratch_bytes(e, m);
        std::vector<std::byte> storage(bytes + 2, std::byte{0x5a});
        auto scratch = std::span(storage).subspan(1, bytes);
        CHECK(forward(e, m, x, scalar, scratch, Backend::Scalar));
        CHECK(forward(e, m, x, actual, scratch, backend));
        CHECK(actual == scalar);
        CHECK(forward(e, m, x, x, scratch, backend));
        CHECK(x == actual);
        CHECK(storage.front() == std::byte{0x5a} && storage.back() == std::byte{0x5a});
        const auto dot_error = relative_rms(gate_out, gate_ref);
        const auto forward_error = relative_rms(actual, ref);
        std::printf("H=%zu I=%zu M=%zu relative RMS GEMV %.6f MLP %.6f\n",
                    h, i, m, dot_error, forward_error);
        CHECK(dot_error < 0.01 && forward_error < 0.03);
    }
}

}  // namespace

int main(int argc, char** argv) {
    CHECK(argc == 2);
    const std::string_view group(argv[1]);
    if (group == "format") format();
    else if (group == "accuracy") accuracy();
    else if (group == "views") views();
    else {
        Backend backend = Backend::Auto;
        if (group == "scalar") backend = Backend::Scalar;
        else if (group == "avx2") backend = Backend::AVX2;
        else if (group == "avx-vnni") backend = Backend::AVXVNNI;
        else CHECK(group == "auto");
        if (!available(backend)) {
            std::puts("Requested ISA unavailable in this build or CPU");
            return 77;
        }
        extreme_dot(backend);
        parity(backend, 512, 256);
        parity(backend, 256, 512);
    }
}
