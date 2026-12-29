#include "check.hpp"
#include <spec_draft/uncertainty.hpp>

#include <array>
#include <limits>
#include <numbers>

using namespace spec_draft;

int main() {
    const auto certain = estimate(std::array{0.0, 1.0, 0.0});
    CHECK(certain && certain->top_index == 1 && certain->p_max == 1.0);
    CHECK(certain->margin == 1.0 && certain->entropy == 0.0);

    const auto singleton = estimate(std::array{0.25});
    CHECK(singleton && singleton->margin == 0.25);
    CHECK(near(singleton->entropy, 0.5 * std::numbers::ln2));

    const auto uniform = estimate(std::array{0.25f, 0.25f, 0.25f, 0.25f});
    CHECK(uniform && uniform->top_index == 0 && uniform->margin == 0.0);
    CHECK(near(uniform->entropy, 2.0 * std::numbers::ln2));

    const auto tie = estimate(std::array{0.1, 0.4, 0.1, 0.4});
    CHECK(tie && tie->top_index == 1 && tie->margin == 0.0);
    const auto truncated = estimate(std::array{0.125, 0.25, 0.0, 0.5});
    CHECK(truncated && truncated->top_index == 3 && truncated->p_max == 0.5);
    CHECK(truncated->margin == 0.25);
    CHECK(near(truncated->entropy, 1.375 * std::numbers::ln2));
    CHECK(estimate(std::array{0.6f, 0.4f}).has_value());

    const double tiny = std::numeric_limits<double>::denorm_min();
    const auto extreme = estimate(std::array{tiny, tiny});
    CHECK(extreme && extreme->p_max == tiny && extreme->entropy > 0.0);

    CHECK(!estimate(std::span<const float>{}));
    CHECK(!estimate(std::array{0.0, -0.0}));
    CHECK(!estimate(std::array{0.9, -0.1}));
    CHECK(!estimate(std::array{1.0000001}));
    CHECK(!estimate(std::array{0.6, 0.401}));
    CHECK(!estimate(std::array{0.1, std::numeric_limits<double>::quiet_NaN()}));
    CHECK(!estimate(std::array{std::numeric_limits<float>::infinity()}));
}
