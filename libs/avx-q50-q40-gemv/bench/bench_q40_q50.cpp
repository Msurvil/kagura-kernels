// SPDX-License-Identifier: MIT
#include <avxq/gemv.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <string_view>
#include <vector>

namespace {
using namespace avxq;
using std::size_t;
using Clock = std::chrono::steady_clock;

const char* name(Backend backend) {
    switch (backend) {
    case Backend::Scalar: return "scalar";
    case Backend::AVX2: return "avx2";
    case Backend::AVXVNNI: return "avx-vnni";
    default: return "auto";
    }
}

void require_ok(Status status) {
    if (status != Status::Ok) {
        std::fprintf(stderr, "Unexpected status %d\n", static_cast<int>(status));
        std::exit(1);
    }
}

template<class W>
void measure(size_t rows, size_t cols, Backend backend) {
    constexpr bool four = std::is_same_v<W, BlockQ4_0>;
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> sample(-1.0f, 1.0f);
    std::vector<W> weights(rows * (cols / QK));
    for (auto& w : weights) {
        std::array<float, QK> block;
        for (auto& f : block) f = sample(rng);
        if constexpr (four) w = quantize_q4_0(block);
        else w = quantize_q5_0(block);
    }
    const MatrixView<W> view{weights, rows, cols};
    std::vector<float> src(max_batch * cols);
    for (auto& f : src) f = sample(rng);
    std::vector<BlockQ8_0> x(src.size() / QK);
    require_ok(quantize_q8_0(src, x));
    std::vector<float> y(max_batch * rows);

    for (size_t m : {1u, 4u, 8u, 16u}) {
        const auto run = [&] { require_ok(gemm(view, x, y, m, backend)); };
        run();
        run();
        std::array<double, 11> times{};
        for (auto& ms : times) {
            const auto start = Clock::now();
            run();
            ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        }
        std::sort(times.begin(), times.end());
        const double median = times[times.size() / 2];
        const double gb_s = static_cast<double>(weights.size() * sizeof(W)) / (1e6 * median);
        const auto output = std::span(y).first(m * rows);
        const double check = std::accumulate(output.begin(), output.end(), 0.0);
        if (!std::isfinite(check) || median <= 0) std::exit(1);
        std::printf("%s  %4zux%4zu  %2zu  %9.3f  %9.3f  %12.4f\n",
                    four ? "Q4_0" : "Q5_0", rows, cols, m, median, gb_s, check);
        std::fflush(stdout);
    }
}
} // namespace

int main(int argc, char** argv) {
    Backend backend = Backend::Auto;
    if (argc > 1) {
        const std::string_view arg(argv[1]);
        if (arg == "scalar") backend = Backend::Scalar;
        else if (arg == "avx2") backend = Backend::AVX2;
        else if (arg == "avx-vnni") backend = Backend::AVXVNNI;
        else if (arg != "auto") {
            std::fprintf(stderr, "Usage: bench_q40_q50 [auto|scalar|avx2|avx-vnni]\n");
            return 1;
        }
    }
    if (!backend_available(backend)) {
        std::fprintf(stderr, "%s unavailable on this CPU or build\n", name(backend));
        return 1;
    }
    std::printf("Backend %s, 1 thread, median of 11 runs, GB/s counts weight bytes once per call\n",
                name(backend == Backend::Auto ? best_backend() : backend));
    std::puts("type  rowsxcols   M         ms       GB/s      checksum");
    measure<BlockQ4_0>(4096, 4096, backend);
    measure<BlockQ5_0>(4096, 4096, backend);
    measure<BlockQ4_0>(5120, 2304, backend);
    measure<BlockQ5_0>(5120, 2304, backend);
}
