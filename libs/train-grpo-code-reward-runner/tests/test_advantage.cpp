#include "grpo/advantage.hpp"
#include "test.hpp"

#include <array>
#include <cstdint>
#include <numeric>

namespace {

void compare_reference(std::span<const double> rewards, double epsilon) {
    // Independent two-pass calculation in the original reward units.
    const long double mean = std::accumulate(rewards.begin(), rewards.end(), 0.0L) / rewards.size();
    long double variance = 0;
    for (const double r : rewards) {
        variance += (r - mean) * (r - mean);
    }
    const long double sd = std::sqrt(variance / rewards.size());
    CHECK(sd > 0);
    std::array<double, grpo::max_group_size> result{};
    const auto out = std::span(result).first(rewards.size());
    grpo::normalize_advantages(rewards, out, {.epsilon = epsilon});
    double sum = 0;
    double squares = 0;
    for (std::size_t i = 0; i < rewards.size(); ++i) {
        const double expected = static_cast<double>((rewards[i] - mean) / (sd + epsilon));
        CHECK(test::near(out[i], expected));
        sum += out[i];
        squares += out[i] * out[i];
    }
    CHECK(std::abs(sum) < 1e-6);
    const double ratio = static_cast<double>(sd / (sd + epsilon));
    CHECK(test::near(squares / static_cast<double>(rewards.size()), ratio * ratio));
}

} // namespace

int main() {
    std::array<double, grpo::max_group_size> data{};
    std::uint32_t state = 24917;
    for (std::size_t n = 4; n <= 32; ++n) {
        const auto group = std::span(data).first(n);
        for (unsigned sample = 0; sample < 128; ++sample) {
            for (double& reward : group) {
                state = state * 1664525u + 1013904223u;
                reward = static_cast<double>(state >> 8) / 8388608.0 - 1.0;
            }
            compare_reference(group, 0.0);
            compare_reference(group, 1e-8);
            compare_reference(group, 0.75);
        }
        for (const double tied : {-1.0, 0.0, 0.1, 1.0}) {
            for (const auto mode : {grpo::AdvantageMode::standard, grpo::AdvantageMode::rank,
                                    grpo::AdvantageMode::clipped}) {
                data.fill(tied);
                grpo::normalize_advantages(group, group, {mode, 0.0});
                for (const double a : group) {
                    CHECK(a == 0.0 && !std::signbit(a));
                }
            }
        }
    }
}
