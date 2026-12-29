#include "lora_svd/lora_svd.hpp"

#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

int main() {
    using clock = std::chrono::steady_clock;
    constexpr std::size_t rows = 5120;
    constexpr std::size_t cols = 2304;
    lora_svd::Matrix matrix(rows, cols);
    for (std::size_t i = 0; i < rows; ++i) {
        for (std::size_t j = 0; j < cols; ++j) {
            matrix(i, j) = std::sin(0.0007 * static_cast<double>(i + 1)) *
                           std::cos(0.0011 * static_cast<double>(j + 3)) +
                           0.001 * static_cast<double>((i * 13 + j * 7) % 17);
        }
    }
    lora_svd::RandomizedSVDOptions options;
    options.rank = 64;
    options.oversample = 8;
    options.power_iterations = 2;
    options.seed = 20261229;
    options.backend = lora_svd::GemmBackend::Auto;
    const auto start_svd = clock::now();
    const auto result = lora_svd::randomized_svd(matrix, options);
    const auto end_svd = clock::now();

    std::vector<lora_svd::LayerSpectrum> layers;
    layers.reserve(40);
    for (std::size_t layer = 0; layer < 40; ++layer) {
        lora_svd::LayerSpectrum spectrum;
        spectrum.name = "layer_" + std::to_string(layer);
        spectrum.rows = 1024;
        spectrum.cols = 1024;
        spectrum.singular_values.resize(64);
        for (std::size_t i = 0; i < spectrum.singular_values.size(); ++i) {
            spectrum.singular_values[i] = 20.0 / (1.0 + static_cast<double>(i)) + 0.01 * static_cast<double>(layer);
        }
        layers.push_back(std::move(spectrum));
    }
    const std::size_t budget = 40 * 32 * (1024 + 1024);
    const auto start_dp = clock::now();
    const auto allocation = lora_svd::optimize_rank_allocation(layers, budget);
    const auto end_dp = clock::now();
    const double svd_ms = std::chrono::duration<double, std::milli>(end_svd - start_svd).count();
    const double dp_ms = std::chrono::duration<double, std::milli>(end_dp - start_dp).count();
    std::cout << std::fixed << std::setprecision(3)
              << "backend=" << (lora_svd::cpu_supports_avx2_fma() ? "AVX2/FMA" : "Scalar")
              << " matrix=" << rows << "x" << cols << " rank=64 q=2"
              << " randomized_svd_ms=" << svd_ms
              << " leading_sigma=" << (result.singular_values.empty() ? 0.0 : result.singular_values.front())
              << " layers=40 dp_ms=" << dp_ms
              << " allocated_parameters=" << allocation.total_parameters
              << " total_error=" << allocation.total_error << '\n';
    return 0;
}
