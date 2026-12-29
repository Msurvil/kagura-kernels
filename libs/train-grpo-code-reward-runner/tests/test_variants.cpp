#include "grpo/advantage.hpp"
#include "test.hpp"

#include <algorithm>
#include <array>
#include <numeric>

int main() {
    using enum grpo::AdvantageMode;
    const std::array scores{0.9, -0.3, 0.8, 0.9, -0.1, -0.1};
    // Sorted ranks 1, 2.5, 2.5, 4, 5.5, 5.5 have mean 3.5.
    const std::array ranks{5.5, 1.0, 4.0, 5.5, 2.5, 2.5};
    std::array<double, 6> out{};
    grpo::normalize_advantages(scores, out, {rank, 0.25});
    const double denominator = std::sqrt(16.5 / 6.0) + 0.25;
    for (std::size_t i = 0; i < scores.size(); ++i) {
        CHECK(test::near(out[i], (ranks[i] - 3.5) / denominator));
    }
    CHECK(test::near(std::accumulate(out.begin(), out.end(), 0.0), 0.0));
    std::array monotone{42.0, 1.0, 2.1, 42.0, 2.0, 2.0};
    grpo::normalize_advantages(monotone, monotone, {rank, 0.25});
    CHECK(monotone == out);

    const std::array skew{1.0, -1.0, -1.0, -1.0};
    std::array<double, 4> clipped_out{};
    grpo::normalize_advantages(skew, clipped_out, {clipped, 0, 1.0});
    CHECK(clipped_out[0] == 1.0);
    CHECK(test::near(clipped_out[1], -1.0 / std::sqrt(3.0)));
    const std::array balanced{-0.5, 0.5, -0.5, 0.5};
    grpo::normalize_advantages(balanced, clipped_out, {clipped, 0, 0.5});
    CHECK(clipped_out == balanced);
    grpo::normalize_advantages(scores, out);
    std::array<double, 6> wide{};
    grpo::normalize_advantages(scores, wide, {clipped, 1e-8, 8});
    CHECK(wide == out);

    std::array<double, 7> overlap{};
    std::copy(scores.begin(), scores.end(), overlap.begin());
    grpo::normalize_advantages(std::span(overlap).first(6), std::span(overlap).last(6));
    CHECK(std::equal(out.begin(), out.end(), overlap.begin() + 1));
}
