// SPDX-License-Identifier: MIT
#include <iq4nl/iq4nl.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <string_view>
#include <vector>

std::size_t allocation_count() noexcept;

namespace {
using namespace iq4nl;

#define CHECK(condition) do { if (!(condition)) { \
    std::fprintf(stderr, "Line %d failed: %s\n", __LINE__, #condition); \
    std::exit(EXIT_FAILURE); \
} } while (false)

constexpr Backend backends[]{Backend::Auto, Backend::Scalar, Backend::AVX2, Backend::AVX_VNNI};

void format() {
    static_assert(QK == 32 && sizeof(BlockIQ4NL) == 18 && sizeof(BlockQ8_0) == 34);
    constexpr int expected[]{-127, -104, -83, -65, -49, -35, -22, -10,
                              1, 13, 25, 38, 53, 69, 89, 113};
    BlockIQ4NL packed[1]{{0xb800, {}}}; // -0.5
    for (int i = 0; i < 16; ++i) {
        CHECK(kvalues_iq4nl[i] == expected[i]);
        CHECK(i == 0 || kvalues_iq4nl[i - 1] < kvalues_iq4nl[i]);
        packed[0].qs[i] = static_cast<std::uint8_t>(i | ((15 - i) << 4));
    }
    float decoded[QK];
    CHECK(dequantize_iq4nl(packed, decoded));
    for (int i = 0; i < 16; ++i) {
        CHECK(decoded[i] == -0.5f * static_cast<float>(expected[i]));
        CHECK(decoded[i + 16] == -0.5f * static_cast<float>(expected[15 - i]));
    }

    CHECK(fp16_to_float(1) == 0x1p-24f);
    CHECK(fp16_to_float(0x400) == 0x1p-14f);
    CHECK(fp16_to_float(0x7bff) == 65504.0f);
    CHECK(std::isinf(fp16_to_float(0xfc00)));
    CHECK(std::signbit(fp16_to_float(0x8000)));
    CHECK(float_to_fp16(0x1p-25f) == 0);
    CHECK(float_to_fp16(3.0f * 0x1p-25f) == 2);
    CHECK(float_to_fp16(1.0f + 0x1p-11f) == 0x3c00);
    CHECK(float_to_fp16(65520.0f) == 0x7c00);
    for (unsigned i = 0; i < 65536; ++i) {
        const float f = fp16_to_float(static_cast<std::uint16_t>(i));
        if ((i & 0x7fffu) > 0x7c00u) {
            CHECK(std::isnan(f));
            CHECK((float_to_fp16(f) & 0x7fffu) > 0x7c00u);
        } else {
            CHECK(float_to_fp16(f) == i);
        }
    }
}

double square(double x) { return x * x; }

// Linear Q4_0 maps the signed largest-magnitude value to code -8.
double linear_error(const float* src) {
    float extreme = 0;
    for (std::size_t i = 0; i < QK; ++i) {
        if (std::abs(src[i]) > std::abs(extreme)) {
            extreme = src[i];
        }
    }
    if (extreme == 0) {
        return 0;
    }
    const float d = extreme / -8;
    const float stored = fp16_to_float(float_to_fp16(d));
    double error = 0;
    for (std::size_t i = 0; i < QK; ++i) {
        const float q = std::clamp(std::round(src[i] / d), -8.0f, 7.0f);
        error += square(src[i] - stored * q);
    }
    return error;
}

void quantization() {
    std::mt19937 rng(2026);
    std::normal_distribution<float> gaussian;
    double iq_error = 0, q4_error = 0;
    constexpr int samples = 2048;
    for (int b = 0; b < samples; ++b) {
        float src[QK], decoded[QK], activations[QK];
        for (float& f : src) {
            f = gaussian(rng);
        }
        BlockIQ4NL w[1];
        BlockQ8_0 x[1];
        CHECK(quantize_iq4nl(src, w));
        CHECK(quantize_q8_0(src, x));
        CHECK(dequantize_iq4nl(w, decoded));
        CHECK(dequantize_q8_0(x, activations));
        const float dw = fp16_to_float(w[0].d);
        const float dx = fp16_to_float(x[0].d);
        CHECK(dw != 0 && dx > 0);
        for (std::size_t i = 0; i < QK; ++i) {
            const float err = std::abs(src[i] - decoded[i]);
            for (auto code : kvalues_iq4nl) {
                CHECK(err <= std::abs(src[i] - dw * code));
            }
            CHECK(std::abs(src[i] - activations[i]) <= 0.57f * dx);
            iq_error += square(err);
        }
        q4_error += linear_error(src);
    }
    std::printf("Gaussian MSE IQ4_NL %.8f, Q4_0 %.8f\n", iq_error / (QK * samples),
                q4_error / (QK * samples));
    CHECK(iq_error < q4_error);

    float zero[QK]{};
    BlockIQ4NL w[1];
    BlockQ8_0 x[1];
    CHECK(quantize_iq4nl(zero, w) && w[0].d == 0);
    CHECK(quantize_q8_0(zero, x) && x[0].d == 0);
    for (auto q : w[0].qs) CHECK(q == 0);
    for (auto q : x[0].qs) CHECK(q == 0);
    zero[3] = std::numeric_limits<float>::max();
    CHECK(quantize_iq4nl(zero, w) && quantize_q8_0(zero, x));
    CHECK(std::abs(fp16_to_float(w[0].d)) == 65504 && x[0].d == 0x7bff);
    CHECK(x[0].qs[3] == 127);
    zero[3] = std::numeric_limits<float>::infinity();
    CHECK(!quantize_iq4nl(zero, w) && !quantize_q8_0(zero, x));
    zero[3] = std::numeric_limits<float>::quiet_NaN();
    CHECK(!quantize_iq4nl(zero, w) && !quantize_q8_0(zero, x));
}

void parity(std::size_t rows, std::size_t cols) {
    std::mt19937 rng(17);
    std::uniform_real_distribution<float> uniform(-1, 1);
    std::vector<float> src(rows * cols), x(16 * cols), dx(x.size());
    for (auto& f : src) f = uniform(rng);
    for (auto& f : x) f = uniform(rng);
    std::vector<BlockIQ4NL> weights(src.size() / QK);
    std::vector<BlockQ8_0> inputs(x.size() / QK), scratch(inputs.size());
    CHECK(quantize_iq4nl(src, weights));
    CHECK(quantize_q8_0(x, inputs));
    CHECK(dequantize_q8_0(inputs, dx));
    const MatrixViewIQ4NL w{weights, rows, cols};
    std::vector<float> scalar(16 * rows), ref(scalar.size()), out(scalar.size() + 1);
    CHECK(gemm(w, inputs, 16, scalar, Backend::Scalar));
    CHECK(gemm_reference(w, dx, 16, ref));
    for (std::size_t i = 0; i < scalar.size(); ++i) {
        CHECK(std::abs(scalar[i] - ref[i]) <= 0.0003f + 0.00003f * std::abs(ref[i]));
    }
    for (std::size_t m = 1; m <= 16; ++m) {
        for (Backend backend : backends) {
            std::fill(out.begin(), out.end(), 12345.0f);
            if (!available(backend)) {
                CHECK(!gemm(w, inputs, m, out, backend));
                CHECK(out[0] == 12345.0f);
                continue;
            }
            CHECK(gemm(w, inputs, m, out, backend));
            CHECK(std::equal(out.data(), out.data() + m * rows, scalar.data()));
            CHECK(out[m * rows] == 12345.0f);
            std::fill(out.begin(), out.end(), 12345.0f);
            CHECK(gemm(w, x, m, out, scratch, backend));
            CHECK(std::equal(out.data(), out.data() + m * rows, scalar.data()));
            CHECK(out[m * rows] == 12345.0f);
        }
    }
    CHECK(gemv(w, inputs, out));
    CHECK(gemv(w, x, out, scratch));
    CHECK(std::equal(out.data(), out.data() + rows, scalar.data()));
}

void wide_rows() {
    // M=7 exercises all three tile widths. Cross each scale cache boundary.
    for (std::size_t stride : {256u, 257u, 512u, 513u, 1024u, 1025u}) {
        std::vector<BlockIQ4NL> w(stride, BlockIQ4NL{1, {}}); // minimum half subnormal
        std::vector<BlockQ8_0> x(7 * stride);
        for (std::size_t a = 0; a < 7; ++a) {
            for (std::size_t b = 0; b < stride; ++b) {
                auto& input = x[a * stride + b];
                input.d = float_to_fp16(static_cast<float>(a + 1));
                input.qs[b % QK] = -1;
            }
        }
        for (auto backend : backends) {
            if (!available(backend)) continue;
            float out[7];
            CHECK(gemm({w, 1, stride * QK}, x, 7, out, backend));
            for (std::size_t a = 0; a < 7; ++a) {
                CHECK(out[a] == static_cast<float>(127 * stride * (a + 1)) * 0x1p-24f);
            }
        }
    }
}

void kernels() {
    CHECK(available(Backend::Auto) && available(Backend::Scalar));
    CHECK(best_backend() == (available(Backend::AVX_VNNI) ? Backend::AVX_VNNI :
                             available(Backend::AVX2) ? Backend::AVX2 : Backend::Scalar));
    std::printf("AVX2 %s, AVX-VNNI %s\n", available(Backend::AVX2) ? "enabled" : "skipped",
                available(Backend::AVX_VNNI) ? "enabled" : "skipped");
    parity(1, QK);
    parity(3, 3 * QK);
    parity(7, 13 * QK);
    parity(2, 4096);
    wide_rows();

    BlockIQ4NL blocks[3]{{0x3c00, {}}, {0, {}}, {0xbc00, {}}};
    BlockQ8_0 inputs[2]{{0x3c00, {}}, {0, {}}};
    for (auto& block : inputs) {
        for (auto& q : block.qs) q = -128;
    }
    for (auto& q : blocks[2].qs) q = 0xff;
    for (auto backend : backends) {
        if (!available(backend)) continue;
        float out[6];
        CHECK(gemm({blocks, 3, QK}, inputs, 2, out, backend));
        CHECK(out[0] == 32 * 128 * 127 && out[1] == 0 && out[2] == 32 * 128 * 113);
        CHECK(out[3] == 0 && out[4] == 0 && out[5] == 0);
    }
}

void boundaries() {
    BlockIQ4NL block[1]{};
    BlockQ8_0 q[1]{};
    float x[QK]{}, y[2]{1, 2};
    const MatrixViewIQ4NL w{block, 1, QK};
    CHECK(!gemm(w, q, 0, y));
    CHECK(!gemm({{}, 0, 0}, q, 17, y));
    CHECK(!gemm({{}, 1, QK}, q, 1, y));
    CHECK(!gemm({block, 1, QK - 1}, q, 1, y));
    CHECK(!gemm({block, std::size_t(-1), QK}, q, 1, y));
    CHECK(!gemm(w, q, 1, {}));
    CHECK(!gemm(w, q, 2, y));
    CHECK(!gemm(w, x, 1, y, {}));
    CHECK(!gemm(w, x, 2, y, q));
    CHECK(!gemm_reference(w, x, 2, y));
    CHECK(!gemv(w, q, y, static_cast<Backend>(999)));
    CHECK(!quantize_iq4nl(x, {}) && !quantize_q8_0(x, {}));
    CHECK(!quantize_iq4nl(y, block) && !quantize_q8_0(y, q));
    CHECK(!dequantize_iq4nl(block, y) && !dequantize_q8_0(q, y));
    CHECK(y[0] == 1 && y[1] == 2);
    CHECK(gemm({{}, 1, 0}, {}, 2, y));
    CHECK(y[0] == 0 && y[1] == 0);
    CHECK(gemm({{}, 0, 0}, {}, 16, {}));
}

void allocations() {
    std::array<float, 16 * QK> x{};
    x.fill(0.375f);
    BlockIQ4NL blocks[16];
    BlockQ8_0 scratch[16];
    float out[256], decoded[16 * QK];
    const MatrixViewIQ4NL w{blocks, 16, QK};
    const auto before = allocation_count();
    CHECK(quantize_iq4nl(x, blocks));
    CHECK(quantize_q8_0(x, scratch));
    CHECK(dequantize_iq4nl(blocks, decoded));
    CHECK(dequantize_q8_0(scratch, decoded));
    CHECK(gemm_reference(w, x, 16, out));
    for (auto backend : backends) {
        if (!available(backend)) continue;
        for (std::size_t m = 1; m <= 16; ++m) {
            CHECK(gemm(w, x, m, out, scratch, backend));
            CHECK(gemm(w, scratch, m, out, backend));
        }
    }
    CHECK(allocation_count() == before);
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 2) return EXIT_FAILURE;
    const std::string_view suite(argv[1]);
    if (suite == "format") format();
    else if (suite == "quantization") quantization();
    else if (suite == "kernels") kernels();
    else if (suite == "boundaries") boundaries();
    else if (suite == "allocations") allocations();
    else return EXIT_FAILURE;
}
