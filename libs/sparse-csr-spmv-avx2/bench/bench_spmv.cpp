// SPDX-License-Identifier: MIT
#include "sparse/spmv.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string_view>

#ifdef SPARSE_HAS_AVX2
void dense_avx2(std::size_t n, const float* a, const float* x, float* y);
#endif

namespace {

using Floats = std::vector<float>;
constexpr std::size_t n = 4096;
static_assert(n % 32 == 0);

void dense_scalar(std::size_t size, const float* a, const float* x, float* y) {
    for (std::size_t r = 0; r < size; ++r) {
        float dot = 0;
        for (std::size_t c = 0; c < size; ++c) dot += a[r * size + c] * x[c];
        y[r] = dot;
    }
}

// Exact multiples of 1/8 keep all dot products representable in FP32.
float sample(std::mt19937& random) {
    const auto v = static_cast<int>(random() & 15u) - 8;
    return static_cast<float>(v < 0 ? v : v + 1) / 8.0f;
}

Floats make_matrix(unsigned sparsity, std::size_t tile, std::mt19937& random) {
    Floats a(n * n);
    auto remaining = (n / tile) * (n / tile);
    auto keep = (remaining * (100 - sparsity) + 50) / 100;
    // Sample without replacement, to the nearest whole element or block.
    for (std::size_t r = 0; r < n; r += tile) {
        for (std::size_t c = 0; c < n; c += tile) {
            const auto pick = (static_cast<std::uint64_t>(random()) * remaining) >> 32;
            --remaining;
            if (pick >= keep) continue;
            --keep;
            for (std::size_t i = 0; i < tile; ++i) {
                for (std::size_t j = 0; j < tile; ++j) a[(r + i) * n + c + j] = sample(random);
            }
        }
    }
    return a;
}

template<class Matrix>
std::size_t matrix_bytes(const Matrix& a) {
    return a.row_ptr().size_bytes() + a.col_idx().size_bytes() + a.values().size_bytes();
}

template<class Run>
void measure(std::string_view name, std::size_t bytes, std::size_t stored, const Floats& expected, Run run) {
    using Clock = std::chrono::steady_clock;
    Floats output(n);
    for (int warmup = 0; warmup < 2; ++warmup) run(output);
    std::array<double, 11> times{};
    for (auto& ms : times) {
        const auto start = Clock::now();
        run(output);
        const auto stop = Clock::now();
        ms = std::chrono::duration<double, std::milli>(stop - start).count();
        if (output != expected) throw std::runtime_error("GEMV outputs disagree");
    }
    std::sort(times.begin(), times.end());
    const auto ms = times[times.size() / 2];
    std::cout << std::setw(10) << name << std::fixed << std::setprecision(3)
              << std::setw(10) << ms << std::setw(12) << static_cast<double>(bytes) / (ms * 1e6)
              << std::setw(12) << 2.0 * static_cast<double>(stored) / (ms * 1e6) << '\n';
}

void benchmark(unsigned sparsity, std::size_t tile) {
    std::mt19937 random(2026u + sparsity);
    const auto dense = make_matrix(sparsity, tile, random);
    const auto csr = sparse::dense_to_csr(n, n, dense);
    const auto bsr = sparse::csr_to_bsr4x4(csr);
    Floats x(n), expected(n);
    for (auto& v : x) v = sample(random);
    dense_scalar(n, dense.data(), x.data(), expected.data());

    std::cout << (tile == 1 ? "Random entries" : "Random 4x4 blocks") << ", "
              << sparsity << "% zeros, nnz=" << csr.values().size()
              << ", blocks=" << bsr.col_idx().size() << '\n';
    measure("CSR", matrix_bytes(csr), csr.values().size(), expected,
            [&](Floats& y) { sparse::spmv_csr_f32(csr, x, y); });
    measure("BSR4x4", matrix_bytes(bsr), bsr.values().size(), expected,
            [&](Floats& y) { sparse::spmv_bsr4x4_f32(bsr, x, y); });
    auto gemv = dense_scalar;
#ifdef SPARSE_HAS_AVX2
    if (sparse::avx2_available()) gemv = dense_avx2;
#endif
    measure("dense", dense.size() * sizeof(float), dense.size(), expected,
            [&](Floats& y) { gemv(n, dense.data(), x.data(), y.data()); });
}

} // namespace

int main() {
    try {
        std::cout << n << "x" << n << " FP32, " << (sparse::avx2_available() ? "AVX2/FMA" : "scalar")
                  << ", median of 11 calls after 2 warmups\n"
                  << "    Format        ms        GB/s     GFLOP/s\n";
        for (auto tile : {1u, 4u}) {
            for (auto percent : {80u, 90u, 95u}) benchmark(percent, tile);
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
