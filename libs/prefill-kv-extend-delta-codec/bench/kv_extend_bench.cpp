#include "kvextend/prefix.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>

namespace bench {

std::uint64_t checksum = 0;

template<class Operation>
void measure(const char* name, std::size_t history, std::size_t budget, Operation op) {
    using Clock = std::chrono::steady_clock;
    const auto repeats = budget / history;
    std::array<double, 5> samples{};
    bench::checksum += op();
    for (double& sample : samples) {
        std::uint64_t sum = 0;
        const auto start = Clock::now();
        for (std::size_t i = 0; i < repeats; ++i) {
            sum += op();
        }
        const auto elapsed = Clock::now() - start;
        bench::checksum += sum;
        sample = std::chrono::duration<double, std::micro>(elapsed).count() /
                 static_cast<double>(repeats);
    }
    std::sort(samples.begin(), samples.end());
    const double us = samples[samples.size() / 2];
    std::cout << std::setw(8) << history << std::setw(18) << name
              << std::fixed << std::setprecision(2)
              << std::setw(15) << static_cast<double>(history) / us
              << std::setw(15) << us << '\n';
}

void run(std::size_t n) {
    std::mt19937 generator(20261229);
    std::vector<kvextend::Token> request(n + 64);
    std::generate(request.begin(), request.end(), [&] { return generator() % 128000u; });
    const auto history = std::span(request).first(n);
    kvextend::Prefix cached;
    for (std::size_t turn = 1024; turn <= n; turn += 1024) {
        cached.extend(history.first(turn));
    }
    const kvextend::Prefix indexed(request);
    if (cached.match(request).reused_tokens != n || cached.match(indexed).reused_tokens != n ||
        cached.digest() != kvextend::Prefix(history).digest()) {
        throw std::runtime_error("benchmark setup mismatch");
    }

    bench::measure("build anchors", n, 1u << 22, [&] {
        const kvextend::Prefix prefix(history);
        return prefix.block_hashes().back() ^ prefix.checkpoints().back()[0];
    });
    bench::measure("raw match", n, 1u << 25, [&] {
        return cached.match(request).reused_tokens;
    });
    bench::measure("indexed match", n, 1u << 29, [&] {
        return cached.match(indexed).reused_tokens;
    });
}

} // namespace bench

int main() {
    std::cout << "B=128 M=8, 64-token append, median of five batches\n"
              << "  tokens         operation      Mtokens/s     us/request\n";
    for (std::size_t n : {32768u, 65536u, 131072u}) {
        bench::run(n);
    }
    std::cout << "checksum " << bench::checksum << '\n';
}
