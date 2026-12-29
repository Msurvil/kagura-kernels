// SPDX-License-Identifier: MIT
#include <nvfp4/nvfp4.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
using namespace nvfp4;

static_assert(sizeof(BlockNVFP4) == 9 && alignof(BlockNVFP4) == 1);
constexpr float inf = std::numeric_limits<float>::infinity();
constexpr float max_float = std::numeric_limits<float>::max();
constexpr float tiny = std::numeric_limits<float>::denorm_min();

// Assertions must run even in Release builds.
#define CHECK(condition) do { if (!(condition)) { \
    std::cerr << __FILE__ << "(" << __LINE__ << ") check failed: " #condition "\n"; \
    throw std::runtime_error("test failure"); \
} } while (false)

bool same(float a, float b) {
    return std::bit_cast<std::uint32_t>(a) == std::bit_cast<std::uint32_t>(b);
}

constexpr std::array<float, 8> levels{0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};

void format() {
    for (unsigned i = 0; i < 16; ++i) {
        const float v = e2m1_to_fp32(static_cast<std::uint8_t>(i));
        CHECK(same(v, i < 8 ? levels[i] : -levels[i - 8]));
        CHECK(fp32_to_e2m1(v) == i);
    }
    for (unsigned i = 0; i < 256; ++i) {
        const float v = e4m3_to_fp32(static_cast<std::uint8_t>(i));
        const int e = static_cast<int>(i >> 3) & 15;
        const int mant = static_cast<int>(i & 7);
        if (e == 15 && mant == 7) {
            CHECK(std::isnan(v));
        } else {
            const float ref = std::ldexp(static_cast<float>(e ? mant + 8 : mant),
                                         std::max(e, 1) - 10);
            CHECK(same(v, i < 128 ? ref : -ref));
        }
        CHECK(fp32_to_e4m3(v) == i);
    }
    auto midpoints = [](unsigned sign, unsigned top, auto decode, auto encode) {
        for (unsigned i = 0; i < top; ++i) {
            const float a = decode(static_cast<std::uint8_t>(i));
            const float b = decode(static_cast<std::uint8_t>(i + 1));
            const float mid = (a + b) / 2.f;
            const unsigned even = i + (i & 1u);
            CHECK(encode(mid) == even);
            CHECK(encode(-mid) == sign + even);
            CHECK(encode(std::nextafter(mid, a)) == i);
            CHECK(encode(std::nextafter(mid, b)) == i + 1);
        }
        CHECK(encode(max_float) == top);
        CHECK(encode(-inf) == sign + top);
    };
    midpoints(8, 7, e2m1_to_fp32, fp32_to_e2m1);
    midpoints(128, 126, e4m3_to_fp32, fp32_to_e4m3);
    CHECK(e4m3_to_fp32(126) == 448.f);
    CHECK(e4m3_to_fp32(1) == 1.f / 512.f);
}

void quantization(Backend backend) {
    std::array<float, 16 * 6> src{};
    src[0] = -2688.f;
    for (std::size_t i = 0; i < 8; ++i) {
        src[16 + i] = levels[i];
        src[24 + i] = -levels[i];
        src[32 + i] = levels[i] / 512.f;
    }
    src[48] = 6.f;
    for (std::size_t i = 1; i < 8; ++i) {
        src[48 + i] = (levels[i] + levels[i - 1]) / 2.f;
        src[56 + i] = -src[48 + i];
    }
    src[64] = 6.f * 1.0625f;  // E4M3 halfway between 1 and 1.125.
    src[80] = 6.f * 1.1875f;  // E4M3 halfway between 1.125 and 1.25.
    std::array<BlockNVFP4, 6> packed{};
    const float g = quantize_fp32_to_nvfp4(src, packed, backend);
    CHECK(g == 1.f);
    CHECK(packed[0].scale_e4m3 == 126 && packed[0].qs[0] == 15);
    CHECK(packed[1].scale_e4m3 == 56);
    for (unsigned i = 0; i < 8; ++i) {
        CHECK(packed[1].qs[i] == 2*i + 16*(2*i + 1));
    }
    CHECK(packed[2].scale_e4m3 == 1);
    CHECK(packed[4].scale_e4m3 == 56 && packed[5].scale_e4m3 == 58);
    std::array<float, 16 * 6> decoded{};
    dequantize_nvfp4_to_fp32(packed, g, decoded, backend);
    for (std::size_t i = 0; i < 48; ++i) CHECK(same(decoded[i], src[i]));
    for (std::size_t i = 1; i < 8; ++i) {
        CHECK(same(decoded[48 + i], levels[i & ~std::size_t{1}]));
        CHECK(same(decoded[56 + i], -decoded[48 + i]));
    }

    src.fill(0.f);
    CHECK(quantize_fp32_to_nvfp4(src, packed, backend) == 1.f);
    for (const auto& b : packed) {
        CHECK(b.scale_e4m3 == 0);
        for (auto q : b.qs) CHECK(q == 0);
    }
    dequantize_nvfp4_to_fp32(packed, 1.f, decoded, backend);
    for (float v : decoded) CHECK(same(v, 0.f));
    CHECK(dot_nvfp4_fp32(packed, 1.f, src, backend) == 0.f);

    for (float peak : {1e-30f, 1.f, 1e30f, max_float, std::numeric_limits<float>::min()}) {
        src.fill(peak * 1e-7f);
        src.back() = -peak;
        const float scale = quantize_fp32_to_nvfp4(src, packed, backend);
        CHECK(scale > 0.f && std::isfinite(scale));
        CHECK(packed.back().scale_e4m3 == 126);
        CHECK((packed.back().qs[7] >> 4) == 15);
        dequantize_nvfp4_to_fp32(packed, scale, decoded, backend);
        for (float v : decoded) CHECK(std::isfinite(v));
        CHECK(std::abs(1.0 + static_cast<double>(decoded.back()) / peak) < 2e-4);
    }
    src.fill(tiny);
    src[16] = -tiny;
    src[32] = 2.f * tiny;
    CHECK(quantize_fp32_to_nvfp4(src, packed, backend) == tiny);
    dequantize_nvfp4_to_fp32(packed, tiny, decoded, backend);
    CHECK(decoded == src);
}

std::vector<float> samples(std::size_t count, unsigned seed) {
    std::mt19937 rng(seed);
    std::vector<float> values(count);
    for (float& v : values) {
        v = static_cast<float>(static_cast<int>(rng() & 65535u) - 32768) / 32768.f;
    }
    return values;
}

void accuracy() {
    // Both baselines use nearest E2M1 rounding and a single per-block scale.
    // FP32 isolates the cost of encoding scales. E4M3 tests fixed global=1.
    for (float amplitude : {1e-5f, 1.f, 1e6f}) {
        auto src = samples(16 * 4096, 17);
        for (std::size_t i = 0; i < src.size(); ++i) {
            src[i] *= std::ldexp(amplitude, -static_cast<int>((i / 16) % 8));
        }
        std::vector<BlockNVFP4> blocks(src.size() / 16);
        std::vector<float> out(src.size());
        const float global = quantize_fp32_to_nvfp4(src, blocks);
        dequantize_nvfp4_to_fp32(blocks, global, out);

        double energy = 0, nv = 0, fp32 = 0, fp8 = 0;
        auto square = [](double v) { return v * v; };
        for (std::size_t b = 0; b < blocks.size(); ++b) {
            const auto block = std::span(src).subspan(b * 16, 16);
            float peak = 0.f;
            for (float v : block) peak = std::max(peak, std::abs(v));
            const float wide = peak / 6.f;
            const float narrow = e4m3_to_fp32(fp32_to_e4m3(wide));
            for (std::size_t i = 0; i < 16; ++i) {
                const float v = block[i];
                auto error = [=](float scale) {
                    const float q = scale == 0.f ? 0.f : e2m1_to_fp32(fp32_to_e2m1(v / scale));
                    return square(v - scale * q);
                };
                fp32 += error(wide);
                fp8 += error(narrow);
                nv += square(v - out[b * 16 + i]);
                energy += square(v);
            }
        }
        std::cout << "amplitude=" << amplitude << " relative RMSE NVFP4=" << std::sqrt(nv / energy)
                  << " FP4+FP32=" << std::sqrt(fp32 / energy)
                  << " FP4+E4M3=" << std::sqrt(fp8 / energy) << '\n';
        CHECK(std::sqrt(nv / energy) < .11);
        CHECK(nv < 1.25 * fp32);
        if (amplitude != 1.f) CHECK(nv < .02 * fp8);
    }
}

void gemv(Backend backend) {
    constexpr std::size_t n = 7;
    for (std::size_t k : {16u, 48u, 256u, 2304u, 4096u}) {
        const auto weights = samples(n * k, 37);
        std::vector<BlockNVFP4> blocks(n * k / 16);
        const float g = quantize_fp32_to_nvfp4(weights, blocks, Backend::Scalar);
        const MatrixViewNVFP4 matrix{blocks, n, k, g};
        std::vector<float> w(n * k);
        dequantize_nvfp4_to_fp32(blocks, g, w, Backend::Scalar);
        const auto input = samples(16 * k, 9);
        std::vector<float> ref(16 * n);
        gemv_nvfp4_fp32(matrix, input, ref, 16, Backend::Scalar);
        for (std::size_t i = 0; i < 16; ++i) {
            for (std::size_t r = 0; r < n; ++r) {
                const auto x = std::span(input).subspan(i * k, k);
                const auto row = matrix.blocks.subspan(r * (k / 16), k / 16);
                const float result = dot_nvfp4_fp32(row, g, x, backend);
                CHECK(same(result, ref[i * n + r]));
                double sum = 0.0, magnitude = 0.0;
                for (std::size_t j = 0; j < k; ++j) {
                    const double product = static_cast<double>(w[r * k + j]) * x[j];
                    sum += product;
                    magnitude += std::abs(product);
                }
                CHECK(std::abs(sum - result) <= 3e-6 * magnitude);
            }
        }
        for (std::size_t m = 1; m <= 16; ++m) {
            std::vector<float> out(n * m, inf);
            gemv_nvfp4_fp32(matrix, std::span(input).first(m * k), out, m, backend);
            CHECK(std::memcmp(ref.data(), out.data(), out.size() * sizeof(float)) == 0);
        }
    }
}

void avx2_parity() {
    CHECK(resolve_backend(Backend::AVX2) == Backend::AVX2);
    quantization(Backend::AVX2);
    gemv(Backend::AVX2);
    constexpr std::size_t count = 4097;
    // Odd offsets exercise unaligned inputs, outputs and packed blocks.
    auto input = samples(count * 16 + 1, 94);
    auto x = std::span(input).subspan(1);
    std::vector<BlockNVFP4> a(count), b(count);
    std::vector<float> out(count * 16), storage(count * 16 + 1);
    auto other = std::span(storage).subspan(1);
    for (std::size_t i = 0; i < x.size(); ++i) {
        x[i] = std::ldexp(x[i], -static_cast<int>((i / 16) % 24));
    }
    for (int exponent : {0, -128, 230}) {
        for (auto& v : x) v = std::ldexp(v, exponent);
        const float ga = quantize_fp32_to_nvfp4(x, a, Backend::Scalar);
        const float gb = quantize_fp32_to_nvfp4(x, b, Backend::AVX2);
        CHECK(same(ga, gb));
        CHECK(std::memcmp(a.data(), b.data(), count * sizeof(BlockNVFP4)) == 0);
        dequantize_nvfp4_to_fp32(a, ga, out, Backend::Scalar);
        dequantize_nvfp4_to_fp32(b, gb, other, Backend::AVX2);
        CHECK(std::memcmp(out.data(), other.data(), other.size_bytes()) == 0);
    }
}

template<class F> void invalid(F f) {
    try {
        f();
    } catch (const std::invalid_argument&) {
        return;
    }
    CHECK(false);
}

void validation() {
    CHECK(resolve_backend(Backend::Scalar) == Backend::Scalar);
    CHECK(resolve_backend(Backend::AVX2) == resolve_backend());
    CHECK(quantize_fp32_to_nvfp4({}, {}) == 1.f);
    dequantize_nvfp4_to_fp32({}, 1.f, {});
    CHECK(dot_nvfp4_fp32({}, 1.f, {}) == 0.f);
    std::array<float, 16> x{};
    std::array<float, 1> y{};
    std::array<BlockNVFP4, 1> b{};
    const MatrixViewNVFP4 w{b, 1, 16, 1.f};
    invalid([&] { (void)quantize_fp32_to_nvfp4(std::span(x).first(15), b); });
    invalid([&] { (void)quantize_fp32_to_nvfp4(x, {}); });
    invalid([&] { dequantize_nvfp4_to_fp32(b, 1.f, {}); });
    invalid([&] { (void)dot_nvfp4_fp32(b, 1.f, y); });
    invalid([&] { gemv_nvfp4_fp32(w, x, y, 0); });
    invalid([&] { gemv_nvfp4_fp32(w, x, y, 17); });
    invalid([&] { gemv_nvfp4_fp32(w, x, y, 2); });
    invalid([&] { gemv_nvfp4_fp32(w, x, {}, 1); });
    invalid([&] { gemv_nvfp4_fp32({b, 1, 15, 1.f}, x, y, 1); });
    invalid([&] { gemv_nvfp4_fp32({b, 0, 16, 1.f}, x, y, 1); });
    invalid([&] { gemv_nvfp4_fp32({b, ~std::size_t{0}, 16, 1.f}, x, y, 1); });
    for (float value : {0.f, -1.f, inf, -inf, std::numeric_limits<float>::quiet_NaN()}) {
        invalid([&] { dequantize_nvfp4_to_fp32(b, value, x); });
        invalid([&] { (void)dot_nvfp4_fp32(b, value, x); });
        if (!std::isfinite(value)) {
            for (auto backend : {Backend::Scalar, Backend::AVX2}) {
                b[0].scale_e4m3 = 42;
                x[8] = value;
                invalid([&] { (void)quantize_fp32_to_nvfp4(x, b, backend); });
                CHECK(b[0].scale_e4m3 == 42);
                x[8] = 0.f;
            }
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    const std::string_view name(argv[1]);
    try {
        if (name == "format") format();
        else if (name == "quantization") quantization(Backend::Scalar);
        else if (name == "accuracy") accuracy();
        else if (name == "gemv") gemv(Backend::Auto);
        else if (name == "validation") validation();
        else if (name == "avx2") {
            if (resolve_backend() != Backend::AVX2) return 77;
            avx2_parity();
        } else return 2;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
    return 0;
}
