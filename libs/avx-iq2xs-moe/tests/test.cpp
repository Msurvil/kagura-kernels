#include "avx_iq2xs/iq2xs.hpp"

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

using namespace avx_iq2xs;

namespace {

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "%s:%d failed %s\n", __FILE__, __LINE__, #expr); \
    std::exit(1); \
} } while (false)

constexpr std::array backends{Backend::Scalar, Backend::AVX2, Backend::AVXVNNI, Backend::Auto};
constexpr auto ok = Status::Ok;
constexpr auto short_buffer = Status::InsufficientBuffer;

struct Matrix {
    std::size_t rows, cols, stride;
    std::vector<std::byte> bytes;

    // Unaligned first row, odd strides, no trailing padding.
    Matrix(std::size_t r, std::size_t c, unsigned seed)
        : rows(r), cols(c), stride(c / QK_K * 74 + 3), bytes(1 + r * stride - 3) {
        std::mt19937 rng(seed);
        for (std::size_t row = 0; row < rows; ++row) {
            for (std::size_t b = 0; b < c / QK_K; ++b) {
                auto* p = bytes.data() + 1 + row * stride + 74 * b;
                const auto d = fp32_to_fp16((0.5f + static_cast<float>(rng() % 256) / 256) /
                                           (42 * std::sqrt(static_cast<float>(c))));
                p[0] = std::byte(d & 255);
                p[1] = std::byte(d >> 8);
                for (int k = 2; k < 74; ++k)
                    p[k] = std::byte(rng() & 255);
            }
        }
    }
    MatrixView view() const {
        return {std::span(bytes).subspan(1), rows, cols, stride};
    }
};

std::vector<float> activations(std::size_t count) {
    std::mt19937 rng(442);
    std::vector<float> x(count);
    for (float& v : x)
        v = std::normal_distribution<float>(0, 0.6f)(rng);
    return x;
}

double relative_error(std::span<const float> ref, std::span<const float> actual) {
    CHECK(ref.size() == actual.size());
    double error = 0, energy = 0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const double diff = ref[i] - actual[i];
        error += diff * diff;
        energy += double(ref[i]) * ref[i];
    }
    CHECK(energy > 0);
    return std::sqrt(error / energy);
}

void format() {
    static_assert(sizeof(BlockIQ2XS) == 74 && sizeof(BlockQ8K) == 292);
    static_assert(iq2xs_grid.size() == 512 && ksigns.size() == 128);
    static_assert(pack_entry(511, 127) == 0xffff);
    std::uint64_t fingerprint = 14695981039346656037ULL;
    std::uint64_t previous = 0;
    for (auto point : iq2xs_grid) {
        CHECK(point > previous);
        previous = point;
        for (unsigned j = 0; j < 8; ++j) {
            const auto mag = (point >> (8 * j)) & 255;
            CHECK(mag == 8 || mag == 25 || mag == 43);
            fingerprint = (fingerprint ^ mag) * 1099511628211ULL;
        }
    }
    CHECK(fingerprint == 0xc9b1ee61e79909bdULL);
    for (unsigned i = 0; i < 128; ++i) {
        CHECK((ksigns[i] & 127u) == i);
        CHECK(std::popcount(ksigns[i]) % 2 == 0);
        for (unsigned grid = 0; grid < 512; ++grid)
            CHECK(pack_entry(grid, i) == i * 512 + grid);
    }

    CHECK(fp16_to_fp32(0x0001) == 0x1p-24f);
    CHECK(fp16_to_fp32(0x7bff) == 65504);
    CHECK(fp32_to_fp16(0x1p-25f) == 0);
    CHECK(fp32_to_fp16(0x1.8p-24f) == 2);
    CHECK(fp32_to_fp16(1 + 0x1p-11f) == 0x3c00);
    CHECK(fp32_to_fp16(65520) == 0x7c00);
    for (unsigned bits = 0; bits < 65536; ++bits) {
        const float x = fp16_to_fp32(static_cast<std::uint16_t>(bits));
        if ((bits & 0x7fff) > 0x7c00)
            CHECK(std::isnan(x) && std::isnan(fp16_to_fp32(fp32_to_fp16(x))));
        else
            CHECK(fp32_to_fp16(x) == bits);
    }

    BlockIQ2XS b{};
    b.d = 0x3c00;
    b.qs[0] = 0x0201;
    b.qs[2] = 0xffff;
    b.scales[0] = 0xf0;
    b.scales[7] = 0x71;
    b.qs[31] = 511;
    std::array<float, QK_K> x;
    dequantize(b, x);
    CHECK(x[0] == -5.375f && x[1] == 1 && x[7] == -1 && x[8] == 1);
    CHECK(x[16] == -166.625f && x[23] == -166.625f && x[24] == 31);
    CHECK(x[224] == 3 && x[240] == 15 && x[255] == 80.625f);
}

void quantization() {
    std::array<float, QK_K> zeros{}, decoded;
    const auto packed = quantize_iq2xs(zeros);
    CHECK(packed.d == 0);
    dequantize(packed, decoded);
    CHECK(decoded == zeros);

    auto x = activations(8 * QK_K);
    std::vector<float> roundtrip(x.size());
    for (int b = 0; b < 8; ++b) {
        const auto block = quantize_iq2xs(std::span(x).subspan(b * QK_K).first<QK_K>());
        dequantize(block, std::span(roundtrip).subspan(b * QK_K).first<QK_K>());
    }
    const double iq_error = relative_error(x, roundtrip);
    std::printf("IQ2_XS relative L2 %.6f\n", iq_error);
    CHECK(iq_error < 0.36);

    std::array<BlockQ8K, 8> q;
    CHECK(quantize_q8_k(x, q) == ok);
    for (std::size_t b = 0; b < q.size(); ++b) {
        for (int g = 0; g < 16; ++g) {
            int sum = 0;
            for (int j = 16 * g; j < 16 * g + 16; ++j) {
                roundtrip[b * QK_K + j] = q[b].d * q[b].qs[j];
                sum += q[b].qs[j];
            }
            CHECK(q[b].bsums[g] == sum);
        }
    }
    const double q_error = relative_error(x, roundtrip);
    std::printf("Q8_K relative L2 %.6f\n", q_error);
    CHECK(q_error < 0.01);
    CHECK(quantize_q8_k(zeros, q) == ok);
    CHECK(q[0].d == 0 && q[0].qs[128] == 0 && q[0].bsums[15] == 0);
    zeros[0] = -128;
    zeros[1] = 128;
    CHECK(quantize_q8_k(zeros, q) == ok);
    CHECK(q[0].d == 1 && q[0].qs[0] == -128 && q[0].qs[1] == 127);
    CHECK(quantize_q8_k(x, {}) == short_buffer);
    CHECK(quantize_q8_k(std::span(x).first(255), q) == Status::InvalidShape);
}

void validation() {
    Matrix a(256, 512, 1), b(256, 512, 2), c(512, 256, 3);
    const ExpertView e{a.view(), b.view(), c.view()};
    CHECK(e.valid());
    auto invalid = [](ExpertView v) {
        CHECK(!v.valid());
        CHECK(scratch_bytes(v, 1) == 0);
        CHECK(forward(v, {}, {}, 1, {}) == Status::InvalidShape);
    };
    auto bad = e;
    bad.gate.cols = 255;
    invalid(bad);
    bad = e;
    bad.up.rows = 0;
    invalid(bad);
    bad = e;
    bad.down.cols = 0;
    invalid(bad);
    bad = e;
    --bad.down.rows;
    invalid(bad);
    bad = e;
    --bad.up.rows;
    invalid(bad);
    bad = e;
    bad.down = e.gate;
    invalid(bad);
    bad = e;
    bad.gate.stride_bytes = 147;
    invalid(bad);
    bad = e;
    bad.up.data = bad.up.data.first(bad.up.data.size() - 1);
    invalid(bad);
    bad = e;
    bad.down.stride_bytes = std::numeric_limits<std::size_t>::max();
    invalid(bad);
    bad = e;
    bad.down.rows = std::numeric_limits<std::size_t>::max();
    invalid(bad);
    bad = e;
    bad.gate.stride_bytes = 0;
    invalid(bad);
    for (std::size_t m : {0, 9}) {
        CHECK(scratch_bytes(e, m) == 0);
        CHECK(forward(e, {}, {}, m, {}) == Status::InvalidShape);
        CHECK(gemv(e.gate, {}, {}, m) == Status::InvalidShape);
        CHECK(gemv_reference(e.gate, {}, {}, m) == Status::InvalidShape);
    }
    std::vector<std::byte> scratch(scratch_bytes(e, 2));
    std::array<float, 1024> x{}, y{};
    std::array<BlockQ8K, 4> q{};
    const auto small = std::span(scratch).first(scratch.size() - 1);
    CHECK(forward(e, x, y, 2, small) == short_buffer);
    CHECK(forward(e, x, {}, 2, scratch) == short_buffer);
    CHECK(forward(e, std::span(x).first(1023), y, 2, scratch) == short_buffer);
    CHECK(gemv(e.gate, q, {}, 2) == short_buffer);
    CHECK(gemv(e.gate, std::span(q).first(3), y, 2) == short_buffer);
    CHECK(gemv_reference(e.gate, {}, y, 2) == short_buffer);
    CHECK(available(Backend::Scalar) && available(Backend::Auto));
    const auto best = available(Backend::AVXVNNI) ? Backend::AVXVNNI :
                      available(Backend::AVX2) ? Backend::AVX2 : Backend::Scalar;
    CHECK(best_backend() == best);
    for (auto backend : {Backend::AVX2, Backend::AVXVNNI, static_cast<Backend>(99)}) {
        if (available(backend))
            continue;
        CHECK(gemv(e.gate, q, y, 2, backend) == Status::UnsupportedBackend);
        CHECK(forward(e, x, y, 2, scratch, backend) == Status::UnsupportedBackend);
    }
}

void kernels() {
    Matrix storage(113, 768, 42);
    const MatrixView w = storage.view();
    for (std::size_t m = 1; m <= max_batch; ++m) {
        const auto x = activations(m * w.cols);
        std::vector<BlockQ8K> q(x.size() / QK_K);
        std::vector<float> decoded(x.size()), ref(m * w.rows), result(ref.size()), scalar(ref.size());
        CHECK(quantize_q8_k(x, q) == ok);
        for (std::size_t j = 0; j < decoded.size(); ++j)
            decoded[j] = q[j / QK_K].d * q[j / QK_K].qs[j % QK_K];
        CHECK(gemv(w, q, scalar, m, Backend::Scalar) == ok);
        CHECK(gemv_reference(w, decoded, ref, m) == ok);
        CHECK(relative_error(ref, scalar) < 2e-6);
        CHECK(gemv_reference(w, x, ref, m) == ok);
        CHECK(relative_error(ref, scalar) < 0.013);
        for (auto backend : backends) {
            if (!available(backend))
                continue;
            CHECK(gemv(w, q, result, m, backend) == ok);
            CHECK(result == scalar);
        }
    }

    // Adversarial lanes hit the maximum unsigned pair and correction terms.
    std::array<std::byte, 74> data;
    data.fill(std::byte{255});
    data[0] = std::byte{0};
    data[1] = std::byte{0x3c};
    const MatrixView edge{data, 1, 256, 74};
    std::array<BlockQ8K, 8> q{};
    for (int t = 0; t < 8; ++t) {
        q[t].d = 1;
        const auto v = static_cast<std::int8_t>(t % 2 ? 127 : -128);
        std::fill_n(q[t].qs, 256, v);
        std::fill_n(q[t].bsums, 16, static_cast<std::int16_t>(16 * v));
    }
    for (int sign : {-1, 1}) {
        if (sign == 1)
            for (int j = 3; j < 66; j += 2)
                data[j] = std::byte{1};
        for (auto backend : backends) {
            if (!available(backend))
                continue;
            std::array<float, 8> y;
            CHECK(gemv(edge, q, y, 8, backend) == ok);
            for (int t = 0; t < 8; ++t)
                CHECK(y[t] == sign * 166.625f * 256 * q[t].qs[0]);
        }
    }
}

void test_forward(std::size_t h, std::size_t i) {
    Matrix gate(i, h, 18), up(i, h, 29), down(h, i, 35);
    const ExpertView e{gate.view(), up.view(), down.view()};
    const auto input = activations(max_batch * h);
    std::vector<float> g(max_batch * i), u(g.size()), ref(input.size());
    CHECK(gemv_reference(e.gate, input, g, max_batch) == ok);
    CHECK(gemv_reference(e.up, input, u, max_batch) == ok);
    for (std::size_t j = 0; j < g.size(); ++j)
        g[j] = u[j] * g[j] / (1 + std::exp(-g[j]));
    CHECK(gemv_reference(e.down, g, ref, max_batch) == ok);

    std::vector<float> single(input.size());
    std::vector<std::byte> work(scratch_bytes(e, 1));
    for (std::size_t t = 0; t < max_batch; ++t) {
        CHECK(forward(e, std::span(input).subspan(t * h, h), std::span(single).subspan(t * h, h),
                      1, work, Backend::Scalar) == ok);
    }
    const double err = relative_error(ref, single);
    std::printf("H=%zu I=%zu gated forward relative L2 %.6f\n", h, i, err);
    CHECK(err < 0.025);

    for (std::size_t m = 1; m <= max_batch; ++m) {
        const auto size = scratch_bytes(e, m);
        std::vector<std::byte> scratch(size + 2, std::byte{0x2a});
        for (auto backend : backends) {
            if (!available(backend))
                continue;
            std::vector<float> y(m * h);
            CHECK(forward(e, input, y, m, std::span(scratch).subspan(1, size), backend) == ok);
            CHECK(std::equal(y.begin(), y.end(), single.begin()));
            CHECK(scratch.front() == std::byte{0x2a} && scratch.back() == std::byte{0x2a});
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    CHECK(argc == 2);
    const std::string_view test = argv[1];
    if (test == "format") format();
    else if (test == "quantization") quantization();
    else if (test == "validation") validation();
    else if (test == "kernels") kernels();
    else if (test == "forward") {
        test_forward(512, 256);
        test_forward(256, 512);
    } else return 1;
}
