// SPDX-License-Identifier: MIT
#include "fp_deterministic_reduce.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <span>
#include <vector>

namespace {

using namespace fp_reduce;
using Sum = float (*)(std::span<const float>);

#if defined(__SIZEOF_FLOAT128__) && !defined(_MSC_VER)
using Oracle = __float128;
constexpr int oracle_bits = 113;
#else
using Oracle = long double;
constexpr int oracle_bits = std::numeric_limits<Oracle>::digits;
#endif

float naive(std::span<const float> x) {
    float sum = 0;
    for (float value : x) {
        sum += value;
    }
    return sum;
}

void measure(const char* name, Sum sum, std::span<const float> x, Oracle reference) {
    // Read the pointer on every iteration so identical calls cannot be hoisted.
    Sum volatile invoke = sum;
    const float result = invoke(x);
    const auto repetitions = (128u * 1024u * 1024u) / x.size_bytes();
    std::array<double, 5> times{};
    for (double& elapsed : times) {
        const auto begin = std::chrono::steady_clock::now();
        for (std::size_t i = 0; i < repetitions; ++i) {
            (void)invoke(x);
        }
        const auto end = std::chrono::steady_clock::now();
        elapsed = std::chrono::duration<double>(end - begin).count();
    }
    std::sort(times.begin(), times.end());
    const double gb = static_cast<double>(x.size_bytes() * repetitions) / 1e9;
    const Oracle diff = static_cast<Oracle>(result) - reference;
    const double error = std::abs(static_cast<double>(reference == 0 ? diff : diff / reference));
    std::cout << std::setw(9) << x.size() << std::setw(14) << name
              << std::fixed << std::setprecision(2) << std::setw(11) << gb / times[2]
              << std::scientific << std::setprecision(3) << std::setw(15) << error << '\n';
}

}  // namespace

int main() {
    std::cout << "One worker, " << (resolve_backend() == Backend::AVX2 ? "AVX2/FMA" : "Scalar")
              << ", reference precision " << oracle_bits << " bits\n"
              << "        N        method       GB/s      rel.error\n";
    for (const std::size_t n : {4096u, 65536u, 1048576u}) {
        std::mt19937 random(12345);
        std::vector<float> x(n);
        Oracle reference = 0;
        for (float& a : x) {
            const auto mantissa = static_cast<int>(random() % 131073u) - 65536;
            const auto exponent = static_cast<int>(random() % 25u) - 28;
            a = std::ldexp(static_cast<float>(mantissa), exponent);
            reference += static_cast<Oracle>(a);
        }
        measure("naive", naive, x, reference);
        measure("Neumaier", [](auto v) { return neumaier_sum_f32(v); }, x, reference);
        measure("pairwise", [](auto v) { return pairwise_tree_sum_f32(v); }, x, reference);
    }
}
