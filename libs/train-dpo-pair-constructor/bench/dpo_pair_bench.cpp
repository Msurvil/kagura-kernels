#include <dpo/builder.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr std::size_t prompts = 7'500;
constexpr std::size_t alternatives = 8;
constexpr std::size_t cap = 6;

struct Fixture {
    std::vector<std::string> hashes;
    std::array<std::string, alternatives> completions;
    std::vector<dpo::Candidate> rows;

    Fixture() : hashes(prompts) {
        std::mt19937 random(2026);
        rows.reserve(prompts * alternatives);
        for (std::size_t j = 0; j < alternatives; ++j) {
            completions[j] = "candidate-" + std::to_string(j);
        }
        for (std::size_t i = 0; i < prompts; ++i) {
            hashes[i] = "task-" + std::to_string(i);
            for (const auto& completion : completions) {
                const auto length = static_cast<std::uint32_t>(32 + random() % 512);
                // A length bonus deliberately contaminates the synthetic reward.
                const double score = static_cast<double>(random() % 1024 + length) / 1536;
                rows.push_back({hashes[i], completion, completion, score, length});
            }
        }
        for (auto n = rows.size(); n > 1; --n) {
            std::swap(rows[n - 1], rows[random() % n]);
        }
    }
};

double measure(dpo::Builder& builder, std::span<const dpo::Candidate> rows, double limit) {
    using Clock = std::chrono::steady_clock;
    const dpo::Config config{.strategy = dpo::Strategy::AllValidMargins, .min_margin = 0.15,
                             .max_len_bias = limit, .max_pairs_per_prompt = cap, .seed = 2026};
    const auto warmup = builder.build(rows, config);
    const auto count = warmup.pairs.size();
    const auto stats = warmup.diagnostics;
    std::array<double, 21> milliseconds{};
    for (auto& duration : milliseconds) {
        const auto start = Clock::now();
        const auto data = builder.build(rows, config);
        const auto end = Clock::now();
        duration = std::chrono::duration<double, std::milli>(end - start).count();
        if (data.pairs.size() != count || data.diagnostics.mean_length_bias != stats.mean_length_bias) {
            throw std::runtime_error("Inconsistent benchmark results");
        }
    }
    std::sort(milliseconds.begin(), milliseconds.end());
    const double median = milliseconds[10];
    std::cout << std::fixed << std::setprecision(2)
              << "max_len_bias=" << limit << " pairs=" << count
              << " covered_prompts=" << stats.covered_prompts
              << " median_ms=" << median << " p95_ms=" << milliseconds[19]
              << " pairs/sec=" << std::setprecision(0) << 1000.0 * static_cast<double>(count) / median
              << " mean_length_bias=" << std::setprecision(6) << stats.mean_length_bias << '\n';
    return stats.mean_length_bias;
}
} // namespace

int main() {
    const Fixture fixture;
    dpo::Builder builder;
    builder.reserve(fixture.rows.size(), prompts * cap);
    std::cout << "candidates=" << fixture.rows.size() << " prompts=" << prompts
              << " samples=21 seed=2026\n";
    const double baseline = measure(builder, fixture.rows, 1.0);
    const double balanced = measure(builder, fixture.rows, 0.2);
    std::cout << std::setprecision(2)
              << "length-bias reduction=" << 100 * (baseline - balanced) / baseline << "%\n";
    return balanced < baseline && balanced <= 0.2 ? 0 : 1;
}
