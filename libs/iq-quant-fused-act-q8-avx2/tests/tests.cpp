// SPDX-License-Identifier: MIT
#include "check.hpp"
#include "iq_quant/fused_swiglu_q8.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iterator>
#include <limits>
#include <random>
#include <string_view>

namespace {
using namespace iq_quant;
using Tile = std::array<float, kBlockSize>;
constexpr Backend modes[] = {Backend::Scalar, Backend::AVX2_FMA, Backend::Auto};
constexpr float max_float = std::numeric_limits<float>::max();
constexpr float unit = std::numeric_limits<float>::denorm_min();

void check_block(const BlockQ8K& block) {
    CHECK(block.d >= 0.0f && std::isfinite(block.d));
    for (std::size_t group = 0; group < 16; ++group) {
        int sum = 0;
        for (std::size_t j = 0; j < 16; ++j) {
            const int q = block.qs[group * 16 + j];
            CHECK(q >= -127 && q <= 127);
            CHECK(std::isfinite(block.d * static_cast<float>(q)));
            sum += q;
        }
        CHECK(block.bsums[group] == sum);
    }
}

void layout() {
    CHECK(sizeof(BlockQ8K) == 292);
    CHECK(alignof(BlockQ8K) == alignof(float));
    CHECK(offsetof(BlockQ8K, qs) == 4 && offsetof(BlockQ8K, bsums) == 260);
    CHECK(kBlocksPerRow == 9 && kBlockSize * kBlocksPerRow == 2304);
}

void dispatch() {
    const Backend best = best_backend();
    CHECK(best == Backend::Scalar || best == Backend::AVX2_FMA);
#if !defined(_MSC_VER)
    CHECK((best == Backend::AVX2_FMA) ==
          (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")));
#endif
    std::printf("Auto selected %s\n", best == Backend::AVX2_FMA ? "AVX2+FMA" : "Scalar");
    Tile gate, up;
    gate.fill(1.5f);
    up.fill(-3.0f);
    BlockQ8K expected;
    fused_swiglu_q8(gate.data(), up.data(), &expected, 1, best);
    for (Backend mode : modes) {
        fused_swiglu_q8(nullptr, nullptr, nullptr, 0, mode);
        fused_swiglu_q8_inplace(nullptr, nullptr, 0, mode);
        swiglu_f32(nullptr, nullptr, nullptr, 0, mode);
        quantize_q8k(nullptr, nullptr, 0, mode);
        BlockQ8K actual;
        fused_swiglu_q8(gate.data(), up.data(), &actual, 1, mode);
        if (mode != Backend::Scalar || best == Backend::Scalar) {
            CHECK(std::memcmp(&actual, &expected, sizeof(expected)) == 0);
        }
    }
}

void swiglu_accuracy() {
    Tile gate, up, y;
    for (Backend mode : modes) {
        double worst = 0.0;
        for (int tile = 0; tile < 512; ++tile) {
            for (std::size_t i = 0; i < kBlockSize; ++i) {
                gate[i] = -80.0f + (static_cast<float>(tile) * 256 + static_cast<float>(i)) *
                                       (160.0f / (512 * 256));
                up[i] = static_cast<float>(static_cast<int>(i % 43) - 21) / 8;
            }
            swiglu_f32(gate.data(), up.data(), y.data(), 1, mode);
            for (std::size_t i = 0; i < kBlockSize; ++i) {
                const double g = gate[i];
                const double exact = (g / (1.0 + std::exp(-g))) * up[i];
                CHECK(std::isfinite(y[i]));
                if (exact == 0.0) {
                    CHECK(y[i] == 0.0f);
                } else {
                    worst = std::max(worst, std::abs((y[i] - exact) / exact));
                }
            }
        }
        CHECK(worst < 1.0e-4);
        std::printf("SwiGLU max relative error %.9g\n", worst);
    }
}

void bsums() {
    Tile x;
    for (int seed = 0; seed < 32; ++seed) {
        for (std::size_t i = 0; i < x.size(); ++i) {
            const int q = (static_cast<int>(i) * 113 + seed * 17) % 255 - 127;
            x[i] = (i < 16) ? -127.0f : ((i < 32) ? 127.0f : static_cast<float>(q));
        }
        for (Backend mode : modes) {
            BlockQ8K out;
            quantize_q8k(x.data(), &out, 1, mode);
            check_block(out);
            CHECK(out.d == 1.0f);
            CHECK(out.bsums[0] == -2032 && out.bsums[1] == 2032);
            for (std::size_t i = 0; i < x.size(); ++i) {
                CHECK(out.qs[i] == x[i]);
            }
        }
    }
}

void rounding() {
    const Tile x{127.0f, -127.0f, 0.5f, -0.5f, 1.5f, -1.5f, 2.5f, -2.5f,
                 126.5f, -126.5f, 0.5001f, -0.5001f};
    const int expected[]{127, -127, 0, 0, 2, -2, 2, -2, 126, -126, 1, -1};
    for (Backend mode : modes) {
        BlockQ8K out;
        quantize_q8k(x.data(), &out, 1, mode);
        CHECK(std::equal(std::begin(expected), std::end(expected), out.qs));
        check_block(out);
    }
}

BlockQ8K edge(const Tile& gate, const Tile& up, Tile& y, Backend mode) {
    BlockQ8K a, b;
    std::memset(&a, 0x55, sizeof(a));
    fused_swiglu_q8(gate.data(), up.data(), &a, 1, mode);
    swiglu_f32(gate.data(), up.data(), y.data(), 1, mode);
    for (float v : y) {
        CHECK(std::isfinite(v));
    }
    quantize_q8k(y.data(), &b, 1, mode);
    CHECK(std::memcmp(&a, &b, sizeof(a)) == 0);
    check_block(a);
    return a;
}

void zero() {
    Tile gate{}, up{}, y;
    const BlockQ8K zeros{};
    for (Backend mode : modes) {
        gate.fill(0.0f);
        up.fill(0.0f);
        for (int i = 0; i < 3; ++i) {
            if (i == 1) {
                up.fill(max_float);
            } else if (i == 2) {
                gate.fill(-max_float);
            }
            const auto block = edge(gate, up, y, mode);
            CHECK(std::memcmp(&block, &zeros, sizeof(block)) == 0);
        }
    }
}

void huge() {
    const Tile gate{max_float, max_float, -max_float, -1000.0f, 1.0e30f, 1.0e30f, 1.0e30f};
    const Tile up{2.0f, -3.0f, max_float, max_float, 1.0e-30f, 1.0e7f, -1.0e7f};
    Tile y;
    for (Backend mode : modes) {
        const auto block = edge(gate, up, y, mode);
        CHECK(y[0] == max_float && y[1] == -max_float);
        CHECK(y[2] == 0.0f && y[3] == 0.0f && std::abs(y[4] - 1.0f) < 1e-6f);
        CHECK(block.qs[0] == 127 && block.qs[1] == -127);
        CHECK(block.qs[5] == 4 && block.qs[6] == -4);
    }
}

void negative() {
    Tile gate, up, y;
    for (std::size_t j = 0; j < kBlockSize; ++j) {
        gate[j] = -(static_cast<float>(j) + 1.0f) * 0.125f;
        up[j] = (j % 3 == 0) ? 1.5f : -0.5f;
    }
    for (Backend mode : modes) {
        const auto block = edge(gate, up, y, mode);
        CHECK(block.qs[0] < 0 && block.qs[1] > 0);
        for (std::size_t i = 0; i < kBlockSize; ++i) {
            const float ref = gate[i] / (1.0f + std::exp(-gate[i])) * up[i];
            CHECK(std::abs(y[i] - ref) < 1e-6f);
        }
    }
}

void subnormal() {
    const Tile gate{2 * unit, -2 * unit, 254 * unit, -254 * unit};
    Tile up, y;
    up.fill(1.0f);
    for (Backend mode : modes) {
        auto block = edge(gate, up, y, mode);
        CHECK(block.d == unit && y[0] == unit && y[1] == -unit);
        CHECK(block.qs[0] == 1 && block.qs[1] == -1);
        CHECK(block.qs[2] == 127 && block.qs[3] == -127);
        const Tile tiny{unit, -unit};
        quantize_q8k(tiny.data(), &block, 1, mode);
        CHECK(block.d == unit && block.qs[0] == 1 && block.qs[1] == -1);
        const Tile clip{180 * unit, -180 * unit};
        quantize_q8k(clip.data(), &block, 1, mode);
        CHECK(block.d == unit && block.qs[0] == 127 && block.qs[1] == -127);
        check_block(block);
    }
}

// Independent FP32 baseline for ordinary finite values. Use the direct sigmoid
// formula and a separate nearest-even Q8 encoder, without production helpers.
BlockQ8K reference(const float* gate, const float* up) {
    Tile y;
    float peak = 0.0f;
    for (std::size_t i = 0; i < kBlockSize; ++i) {
        y[i] = gate[i] / (1.0f + std::exp(-gate[i])) * up[i];
        peak = std::max(peak, std::abs(y[i]));
    }
    BlockQ8K block{};
    block.d = peak / 127.0f;
    if (peak > 0.0f) {
        for (std::size_t i = 0; i < kBlockSize; ++i) {
            block.qs[i] = static_cast<std::int8_t>(std::nearbyint(y[i] / block.d));
            block.bsums[i / 16] = static_cast<std::int16_t>(block.bsums[i / 16] + block.qs[i]);
        }
    }
    return block;
}

struct Inputs {
    // Deliberately offset the input pointers from a SIMD boundary.
    alignas(32) std::array<float, 8 * kIntermediateSize + 2> g, u;
    float* gate() { return g.data() + 1; }
    float* up() { return u.data() + 1; }
    Inputs() {
        std::mt19937 rng(2026);
        for (std::size_t i = 0; i < g.size(); ++i) {
            g[i] = static_cast<float>(rng() >> 8) * 0x1p-20f - 8.0f;
            u[i] = static_cast<float>(rng() >> 8) * 0x1p-21f - 4.0f;
        }
    }
};

void batch_parity() {
    Inputs in;
    constexpr auto max_blocks = 8 * kBlocksPerRow;
    BlockQ8K fused[max_blocks], unfused[max_blocks], ref[max_blocks];
    float tmp[max_blocks * kBlockSize];
    for (std::size_t b = 0; b < max_blocks; ++b) {
        ref[b] = reference(in.gate() + b * kBlockSize, in.up() + b * kBlockSize);
    }
    double max_error = 0.0, min_cosine = 1.0;
    for (Backend mode : modes) {
        for (std::size_t m = 1; m <= 8; ++m) {
            const auto blocks = m * kBlocksPerRow;
            fused_swiglu_q8(in.gate(), in.up(), fused, blocks, mode);
            swiglu_f32(in.gate(), in.up(), tmp, blocks, mode);
            quantize_q8k(tmp, unfused, blocks, mode);
            CHECK(std::memcmp(fused, unfused, sizeof(BlockQ8K) * blocks) == 0);
            double dot = 0.0, xx = 0.0, yy = 0.0;
            for (std::size_t b = 0; b < blocks; ++b) {
                check_block(fused[b]);
                for (std::size_t j = 0; j < kBlockSize; ++j) {
                    const double x = fused[b].d * fused[b].qs[j];
                    const double y = ref[b].d * ref[b].qs[j];
                    max_error = std::max(max_error, std::abs(x - y));
                    dot += x * y;
                    xx += x * x;
                    yy += y * y;
                }
            }
            CHECK(xx > 0.0 && yy > 0.0);
            min_cosine = std::min(min_cosine, dot / std::sqrt(xx * yy));
        }
    }
    std::printf("M=1..8 I=2304 max_abs_err=%.9g min_cosine=%.12f\n", max_error, min_cosine);
    CHECK(max_error < 1e-4 && min_cosine >= 0.99999);
}

void inplace() {
    Inputs in;
    BlockQ8K expected[8 * kBlocksPerRow];
    for (Backend mode : modes) {
        for (std::size_t m = 1; m <= 8; ++m) {
            const auto count = m * kBlocksPerRow;
            auto scratch = in.g;
            fused_swiglu_q8(in.gate(), in.up(), expected, count, mode);
            fused_swiglu_q8_inplace(scratch.data() + 1, in.up(), count, mode);
            CHECK(std::memcmp(scratch.data() + 1, expected, count * sizeof(BlockQ8K)) == 0);
            CHECK(scratch.front() == in.g.front());
            const auto end = 1 + count * sizeof(BlockQ8K) / sizeof(float);
            CHECK(std::memcmp(scratch.data() + end, in.g.data() + end,
                              (in.g.size() - end) * sizeof(float)) == 0);
        }
    }
}
} // namespace

int main(int argc, char** argv) {
    CHECK(argc == 2);
    const std::string_view name = argv[1];
    if (name == "exp_accuracy") {
        if (iq_quant::best_backend() != iq_quant::Backend::AVX2_FMA) {
            return 77;
        }
        check_exp_avx2();
        return 0;
    }
    struct Test { std::string_view name; void (*run)(); };
    const Test tests[] = {
        {"layout", layout}, {"dispatch", dispatch}, {"swiglu_accuracy", swiglu_accuracy},
        {"bsums", bsums}, {"rounding", rounding}, {"zero", zero}, {"huge", huge},
        {"negative", negative}, {"subnormal", subnormal}, {"batch_parity", batch_parity},
        {"inplace", inplace}, {"allocations", check_allocations}
    };
    for (const auto& test : tests) {
        if (test.name == name) {
            test.run();
            return 0;
        }
    }
    return EXIT_FAILURE;
}
