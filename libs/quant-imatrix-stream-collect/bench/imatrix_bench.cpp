#include "imatrix/collector.hpp"

#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <type_traits>

namespace {
constexpr std::size_t tokens = 4096;
constexpr std::size_t width = 5120;
constexpr int trials = 7;

template<class T>
void measure(std::span<const T> input, imatrix::Summation mode) {
    using Clock = std::chrono::steady_clock;
    constexpr bool fp32 = std::is_same_v<T, float>;
    std::vector<double> reference;
    for (auto backend : {imatrix::Backend::scalar, imatrix::Backend::avx2}) {
        const bool scalar = backend == imatrix::Backend::scalar;
        if (!scalar && !imatrix::avx2_available()) continue;
        std::array<double, trials> times{};
        for (int trial = -1; trial < trials; ++trial) {
            imatrix::Tensor tensor(width, {mode});
            const auto start = Clock::now();
            if constexpr (fp32) tensor.add(input, backend);
            else tensor.add_bf16(input, backend);
            const auto end = Clock::now();
            if (trial >= 0) times[trial] = std::chrono::duration<double>(end - start).count();
            if (reference.empty())
                reference.assign(tensor.sum_sq().begin(), tensor.sum_sq().end());
            if (tensor.n_tokens() != tokens || !std::ranges::equal(reference, tensor.sum_sq()))
                throw std::runtime_error("benchmark parity check failed");
        }
        std::sort(times.begin(), times.end());
        const auto seconds = times[trials / 2];
        std::cout << (fp32 ? "FP32" : "BF16")
                  << std::setw(8) << (mode == imatrix::Summation::fp64 ? "FP64" : "Exact")
                  << std::setw(12) << (scalar ? "Scalar" : "AVX2/FMA")
                  << std::setw(12) << seconds * 1e3
                  << std::setw(12) << input.size_bytes() / seconds * 1e-9
                  << std::setw(12) << input.size() / seconds * 1e-6 << '\n';
    }
}
} // namespace

int main() {
    std::vector<float> activations(tokens * width);
    std::vector<std::uint16_t> packed(activations.size());
    std::mt19937 rng(2026);
    for (std::size_t i = 0; i < activations.size(); ++i) {
        // Independent sign and mantissa, with one of six binary exponents.
        const auto exponent = static_cast<std::uint32_t>(124 + rng() % 6);
        const auto bits = static_cast<std::uint32_t>(rng() & 0x807fffffu) | (exponent << 23);
        activations[i] = std::bit_cast<float>(bits);
        packed[i] = static_cast<std::uint16_t>(bits >> 16);
    }
    std::cout << tokens << " tokens x " << width << " channels, median of " << trials
              << " batches after warmup\n";
    if (!imatrix::avx2_available()) std::cout << "AVX2/FMA unavailable, scalar only\n";
    std::cout << "Type     Sum     Backend    ms/batch        GB/s     Mvals/s\n"
              << std::fixed << std::setprecision(3);
    for (auto mode : {imatrix::Summation::fp64, imatrix::Summation::exact}) {
        ::measure<float>(activations, mode);
        ::measure<std::uint16_t>(packed, mode);
    }
}
