#include "workload.hpp"

#include <chrono>
#include <iomanip>
#include <iostream>
#include <utility>

int main() {
    constexpr std::uint32_t seed = 0xA11A51U;
    constexpr std::size_t count = 4096;
    constexpr std::size_t rounds = 256;
    auto batch = workload::generate(seed, count);
    const graph_alias::Verifier verifier(std::move(batch.graph));

    std::size_t safe = 0;
    std::size_t false_positives = 0;
    std::size_t false_negatives = 0;
    for (const auto& candidate : batch.cases) {
        const bool accepted = verifier.check(candidate.op, {0, 1}).safe();
        safe += candidate.expected;
        false_positives += accepted && !candidate.expected;
        false_negatives += !accepted && candidate.expected;
    }
    std::cout << "seed=0x" << std::hex << seed << std::dec << " cases=" << count
              << " safe=" << safe << " unsafe=" << count - safe
              << " false_positives=" << false_positives
              << " false_negatives=" << false_negatives << '\n';
    if (false_positives || false_negatives || !safe || safe == count) return 1;

    std::size_t accepted = 0;
    const auto start = std::chrono::steady_clock::now();
    for (std::size_t round = 0; round < rounds; ++round) {
        for (const auto& candidate : batch.cases) {
            accepted += verifier.check(candidate.op, {0, 1}).safe();
        }
    }
    const auto elapsed = std::chrono::steady_clock::now() - start;
    const double seconds = std::chrono::duration<double>(elapsed).count();
    constexpr auto checks = count * rounds;
    if (accepted != safe * rounds || seconds <= 0) return 1;
    std::cout << std::fixed << std::setprecision(2) << "checks=" << checks
              << " throughput=" << checks / seconds / 1e6 << " Mchecks/s"
              << " mean_latency=" << seconds * 1e9 / checks << " ns/check\n";
    return 0;
}
