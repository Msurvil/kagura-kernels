// SPDX-License-Identifier: MIT
#include "avx_q8k_gemv.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <string_view>
#include <vector>

namespace {
using namespace q8k;
using Clock = std::chrono::steady_clock;

void fill(std::vector<BlockQ8K>& blocks) {
    static std::uint32_t state = 83219;
    float samples[QK_K];
    for (auto& block : blocks) {
        for (auto& v : samples) {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            v = static_cast<float>(static_cast<int>(state >> 8) - 8388608) / 8388608.f;
        }
        quantize_q8k(samples, &block, 1);
    }
}

void measure(std::size_t n, std::size_t k, Backend backend) {
    std::vector<BlockQ8K> weights(n * k / QK_K), inputs(16 * k / QK_K);
    std::vector<float> out(16 * n);
    fill(weights);
    fill(inputs);
    for (std::size_t m : {1u, 4u, 8u, 16u}) {
        const auto run = [&] {
            if (!gemm_q8k_f32({weights.data(), n, k}, {inputs.data(), m, k},
                              out.data(), n, backend)) std::abort();
        };
        run();
        run();
        std::array<double, 9> samples;
        for (double& ms : samples) {
            const auto start = Clock::now();
            int iters = 0;
            double elapsed;
            do {
                run();
                ++iters;
                elapsed = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
            } while (elapsed < 30.);
            ms = elapsed / iters;
        }
        std::sort(samples.begin(), samples.end());
        const double ms = samples[samples.size() / 2];
        const double gb_sec = static_cast<double>(weights.size() * sizeof(BlockQ8K)) / (ms * 1e6);
        const double gflops = 2. * static_cast<double>(n * k * m) / (ms * 1e6);
        const double checksum = std::accumulate(out.data(), out.data() + m * n, 0.);
        std::printf("%5zu %5zu %3zu %9.4f %9.2f %10.2f %14.5f\n",
                    n, k, m, ms, gb_sec, gflops, checksum);
    }
}

} // namespace

int main(int argc, char** argv) {
    const std::string_view arg = argc == 1 ? "auto" : argc == 2 ? argv[1] : "";
    Backend backend = Backend::Auto;
    if (arg == "scalar") backend = Backend::Scalar;
    else if (arg == "avx2") backend = Backend::AVX2;
    else if (arg == "vnni") backend = Backend::AVXVNNI;
    else if (arg != "auto") {
        std::fprintf(stderr, "Usage: bench_q8k [auto|scalar|avx2|vnni]\n");
        return 1;
    }
    if (!is_supported(backend)) {
        std::fprintf(stderr, "Requested backend unavailable\n");
        return 1;
    }
    const Backend selected = backend == Backend::Auto ? best_backend() : backend;
    const char* name = selected == Backend::AVXVNNI ? "AVX-VNNI" :
                       selected == Backend::AVX2 ? "AVX2" : "Scalar";
    std::printf("%s, single thread, median of 9 runs, weight GB/s\n", name);
    std::puts("    N     K   M        ms      GB/s    GFLOP/s       checksum");
    measure(4096, 4096, backend);
    measure(5120, 2304, backend);
}
