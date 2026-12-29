#include "grpo/advantage.hpp"
#include "grpo/reward.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <vector>

namespace {
constexpr std::size_t corpus_size = 16384;
constexpr std::size_t passes = 8;
constexpr std::size_t groups = corpus_size * passes;

template<std::size_t G>
using CandidateGroup = std::array<grpo::Evaluation, G>;

template<std::size_t G>
std::vector<CandidateGroup<G>> make_inputs() {
    using namespace std::chrono_literals;
    std::uint32_t state = 0x3ef24b71u;
    const auto next = [&] {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return state;
    };
    std::vector<CandidateGroup<G>> corpus(corpus_size);
    for (auto& group : corpus) {
        for (auto& input : group) {
            input.compiled = next() % 10 != 0;
            input.warning_free = next() % 4 != 0;
            input.total = 20;
            input.passed = next() % 21;
            input.sanitizer_clean = next() % 5 != 0;
            input.runtime = std::chrono::milliseconds(next() % 150);
            input.runtime_budget = 100ms;
            input.timed_out = input.runtime > 125ms;
            input.formatted = next() % 8 != 0;
            input.source_bytes = next() % 3000;
            input.byte_budget = 2000;
        }
    }
    return corpus;
}

template<std::size_t G>
double score(const std::vector<CandidateGroup<G>>& corpus) {
    const grpo::CodeRewardEvaluator evaluator;
    std::array<double, G> rewards{};
    std::array<double, G> advantages{};
    double checksum = 0;
    for (const auto& group : corpus) {
        for (std::size_t i = 0; i < G; ++i) {
            rewards[i] = evaluator.evaluate(group[i]).value();
        }
        grpo::normalize_advantages(rewards, advantages);
        checksum += advantages.front() - advantages.back();
    }
    return checksum;
}

template<std::size_t G>
void measure() {
    using Clock = std::chrono::steady_clock;
    const auto corpus = make_inputs<G>();
    double checksum = score(corpus);
    std::array<double, 5> times{};
    for (double& seconds : times) {
        const auto start = Clock::now();
        for (std::size_t pass = 0; pass < passes; ++pass) {
            checksum += score(corpus);
        }
        seconds = std::chrono::duration<double>(Clock::now() - start).count();
    }
    std::sort(times.begin(), times.end());
    const double seconds = times[times.size() / 2];
    std::cout << "G=" << G << "  groups/sample=" << groups << std::fixed
              << std::setprecision(0) << "  groups/sec=" << groups / seconds
              << std::setprecision(2) << "  ns/group=" << seconds * 1e9 / groups
              << std::setprecision(9) << "  checksum=" << checksum << '\n';
}
} // namespace

int main() {
    std::cout << "Reward scoring + standard GRPO (median of 5 samples)\n";
    measure<8>();
    measure<16>();
}
