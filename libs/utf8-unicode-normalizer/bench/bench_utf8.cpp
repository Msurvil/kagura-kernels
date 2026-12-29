// SPDX-License-Identifier: MIT
#include "utf8_unicode_normalizer.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <string>
#include <string_view>

namespace {

using View = std::string_view;
using Clock = std::chrono::steady_clock;

std::string payload(View line) {
    std::string data;
    constexpr std::size_t target = 1024 * 1024;
    data.reserve(target + line.size());
    while (data.size() < target) data += line;
    return data;
}

std::uint64_t checksum = 0;

template<class Operation>
double bytes_per_second(View data, Operation operation) {
    using namespace std::chrono_literals;
    checksum += operation(data);
    std::array<double, 5> rates{};
    for (auto& rate : rates) {
        std::size_t iterations = 0;
        const auto start = Clock::now();
        Clock::duration elapsed{};
        do {
            std::atomic_signal_fence(std::memory_order_seq_cst);
            checksum += operation(data);
            ++iterations;
            elapsed = Clock::now() - start;
        } while (elapsed < 40ms);
        rate = static_cast<double>(data.size() * iterations)
             / std::chrono::duration<double>(elapsed).count();
    }
    std::sort(rates.begin(), rates.end());
    return rates[rates.size() / 2];
}

void benchmark(View name, const std::string& data) {
    using utf8::Backend;
    const auto validate = [&](Backend backend) {
        return bytes_per_second(data, [backend](View s) {
            return utf8::validate_utf8(s, backend).valid ? s.size() : 0;
        }) / 1e9;
    };
    const double scalar = validate(Backend::Scalar);
    const double automatic = validate(Backend::Auto);
    const double tokenize = bytes_per_second(data, [](View s) {
        std::size_t spans = 0;
        utf8::pretokenize_scan(s, [&](View) { ++spans; });
        return spans;
    }) / 1e6;
    const double iterate = bytes_per_second(data, [](View s) {
        std::uint64_t sum = 0;
        utf8::for_each_codepoint(s, [&](char32_t cp) { sum += cp; });
        return sum;
    }) / 1e6;
    std::cout << std::left << std::setw(14) << name << std::right << std::setw(14) << scalar
              << std::setw(14) << automatic << std::setw(16) << tokenize
              << std::setw(16) << iterate << '\n';
}

} // namespace

int main() {
    std::cout << "Selected backend "
              << (utf8::active_backend() == utf8::Backend::AVX2 ? "AVX2" : "Scalar")
              << "\nMedian of 5 samples, >=40 ms each, ~1 MiB per payload\n"
              << "Payload        Scalar GB/s     Auto GB/s     Split MB/s    Iterate MB/s\n"
              << std::fixed << std::setprecision(2);
    benchmark("ASCII", payload("We're reading 27 short words, tabs\tand other punctuation!\n"));
    benchmark("Mixed code", payload("if (value_2 >= 42) { emit(\"café λ 中文\"); } // Δ = 3.14\n"));
    benchmark("CJK+emoji", payload("春の朝、空は青い。你好世界！🌏🚀 한글 문장🙂\n"));
    std::cout << "Checksum " << checksum << '\n';
}
