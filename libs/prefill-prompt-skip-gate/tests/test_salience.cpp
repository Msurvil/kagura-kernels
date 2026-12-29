#include "check.hpp"
#include "prompt_skip/salience.hpp"

#include <array>
#include <cmath>
#include <limits>

namespace ps = prompt_skip;

int main() {
    const std::array<float, 6> tokens{3, -4, 0, 0, 0, 0};
    const std::array<float, 6> deltas{-2, 2, 1, 5, 12, 0};
    const std::array<float, 8> probs{0.5f, 0.5f, 0, 0, 1, 0, 0, 0};
    std::array<double, 2> scores{};
    ps::score_tokens({3, 4, tokens, probs, deltas}, {2, 3, 4}, scores, ps::Backend::scalar);
    CHECK(scores[0] == 10.0 + 3.0 * std::log(2.0) + 12.0);
    CHECK(scores[1] == 52.0);

    const std::array<float, 8> routing{0.25f, 0.25f, 0.25f, 0.25f, 0.75f, 0.125f, 0.125f, 0};
    ps::score_tokens({0, 4, {}, routing, {}}, {0, 1, 0}, scores);
    CHECK(std::abs(scores[0] - std::log(4.0)) < 1e-15);
    CHECK(std::abs(scores[1] + 0.75 * std::log(0.75) + 0.25 * std::log(0.125)) < 1e-15);

    constexpr float huge = std::numeric_limits<float>::max();
    constexpr float tiny = std::numeric_limits<float>::min();
    const std::array<float, 4> extremes{-huge, huge, tiny, -tiny};
    ps::score_tokens({2, 0, extremes, {}, {}}, {huge, 0, 0}, scores);
    CHECK(std::isfinite(scores[0]));
    CHECK(scores[0] > static_cast<double>(huge) * huge);
    CHECK(std::abs(scores[1] - std::sqrt(2.0) * tiny * huge) < 1e-14);

    ps::score_tokens({}, {0, 0, 0}, scores);
    CHECK(scores[0] == 0.0 && scores[1] == 0.0);
    ps::score_tokens({}, {}, {});
}
