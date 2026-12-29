// SPDX-License-Identifier: MIT
#include "iq_quant/fused_swiglu_q8.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <emmintrin.h>
#include <random>
#include <string_view>
#include <vector>

namespace {
using namespace iq_quant;
using Clock = std::chrono::steady_clock;
constexpr std::size_t trials = 11;
using Times = std::array<double, trials>;

template<class T>
void flush(const std::vector<T>& v) {
    const auto* p = reinterpret_cast<const unsigned char*>(v.data());
    const auto bytes = v.size() * sizeof(T);
    for (std::size_t i = 0; i < bytes; i += 64) {
        _mm_clflush(p + i);
    }
    _mm_clflush(p + bytes - 1);
}

struct Work {
    std::size_t blocks;
    std::size_t elements;
    Backend backend;
    std::vector<float> gate, up, tmp;
    std::vector<BlockQ8K> out;

    Work(std::size_t m, std::size_t experts, Backend mode)
        : blocks(m * kBlocksPerRow), elements(blocks * kBlockSize), backend(mode),
          gate(experts * elements), up(gate.size()), tmp(gate.size()), out(experts * blocks) {
        std::mt19937 rng(123);
        std::uniform_real_distribution<float> sample(-4.0f, 4.0f);
        for (std::size_t i = 0; i < gate.size(); ++i) {
            gate[i] = sample(rng);
            up[i] = sample(rng);
        }
    }

    template<bool Fused>
    void run(std::size_t expert) {
        const auto offset = expert * elements;
        const auto* g = gate.data() + offset;
        const auto* u = up.data() + offset;
        auto* q = out.data() + expert * blocks;
        if constexpr (Fused) {
            fused_swiglu_q8(g, u, q, blocks, backend);
        } else {
            float* y = tmp.data() + offset;
            swiglu_f32(g, u, y, blocks, backend);
            quantize_q8k(y, q, blocks, backend);
        }
    }

    void verify() {
        run<false>(0);
        std::array<BlockQ8K, 8 * kBlocksPerRow> baseline;
        std::copy_n(out.data(), blocks, baseline.data());
        run<true>(0);
        if (std::memcmp(out.data(), baseline.data(), blocks * sizeof(BlockQ8K)) != 0) {
            std::fprintf(stderr, "Fused output differs from two-pass output\n");
            std::exit(EXIT_FAILURE);
        }
    }

    template<bool Fused>
    double measure(bool cold, std::size_t reps, double& checksum) {
        if (cold) {
            _mm_mfence();
            flush(gate);
            flush(up);
            flush(tmp);
            flush(out);
            _mm_mfence();
        } else {
            run<Fused>(0);
        }
        const auto start = Clock::now();
        for (std::size_t i = 0; i < reps; ++i) {
            run<Fused>(cold ? i : 0);
            std::atomic_signal_fence(std::memory_order_seq_cst);
        }
        const auto stop = Clock::now();
        for (const auto& b : out) {
            checksum += static_cast<double>(b.d) * b.bsums[0];
        }
        return std::chrono::duration<double, std::micro>(stop - start).count() /
               static_cast<double>(reps);
    }
};

double median(Times samples) {
    std::sort(samples.begin(), samples.end());
    return samples[trials / 2];
}

void compare(std::size_t m, bool cold, Backend mode, double& checksum) {
    const auto reps = (cold ? 128u : 2048u) / m;
    Work work(m, cold ? reps : 1, mode);
    work.verify();
    Times two_pass, fused;
    for (std::size_t i = 0; i < trials; ++i) {
        // Alternate who goes first to limit frequency and order bias.
        if (i % 2 == 0) {
            two_pass[i] = work.measure<false>(cold, reps, checksum);
            fused[i] = work.measure<true>(cold, reps, checksum);
        } else {
            fused[i] = work.measure<true>(cold, reps, checksum);
            two_pass[i] = work.measure<false>(cold, reps, checksum);
        }
    }
    const double base = median(two_pass);
    const double fast = median(fused);
    std::printf("%5s %2zu %17.3f %15.3f %8.3fx %24zu\n",
                cold ? "cold" : "hot", m, base, fast, base / fast,
                2 * work.elements * sizeof(float));
}
} // namespace

int main(int argc, char** argv) {
    if (argc > 2 || (argc == 2 && std::string_view(argv[1]) != "--scalar")) {
        std::fprintf(stderr, "Usage: bench_fused_swiglu_q8 [--scalar]\n");
        return EXIT_FAILURE;
    }
    const auto mode = argc == 2 ? Backend::Scalar : best_backend();
    std::printf("Backend %s, I=%zu, median of %zu trials, one expert processes M rows\n",
                mode == Backend::AVX2_FMA ? "AVX2+FMA" : "Scalar", kIntermediateSize, trials);
    std::puts("DDR5 estimate assumes the entire FP32 write and read reach memory.");
    std::puts("cache  M unfused us/expert fused us/expert  speedup est. DDR5 B saved/expert");
    double checksum = 0;
    for (bool cold : {false, true}) {
        for (std::size_t m : {1u, 4u, 5u, 8u}) {
            compare(m, cold, mode, checksum);
        }
    }
    std::printf("checksum %.9g\n", checksum);
}
