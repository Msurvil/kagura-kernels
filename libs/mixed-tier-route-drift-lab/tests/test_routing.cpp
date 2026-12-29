#include "check.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <numeric>

using namespace route_drift;
using namespace test;

int main() {
    const std::array logits{
        1.f, 5.f, 2.f, 5.f, 4.f, 4.f,
        -3.f, -5.f, -4.f, -9.f, -5.f, -8.f
    };
    std::array<Route, 2> selected;
    std::array<double, 2> margins{};
    select_routes(logits, 6, 3, selected);
    batch_margins(logits, 6, 3, margins);
    check(std::ranges::equal(selected[0].ids(), std::array<Expert, 3>{1, 3, 4}));
    check(std::ranges::equal(selected[1].ids(), std::array<Expert, 3>{0, 2, 1}));
    near(selected[0].weights()[0], 1.0 / (2.0 + std::exp(-1.0)));
    near(selected[0].weights()[2], 1.0 / (2.0 * std::exp(1.0) + 1.0));
    for (std::size_t i = 0; i < selected.size(); ++i) {
        near(margins[i], 0.0);
        near(selected[i].margin(), margins[i]);
        near(std::accumulate(selected[i].weights().begin(), selected[i].weights().end(), 0.0), 1.0);
    }
    select_routes(logits, 6, 2, selected);
    near(selected[0].margin(), 1.0);
    near(selected[1].margin(), 1.0);
    check(selected[0].ids().size() == 2);

    constexpr float big = std::numeric_limits<float>::max();
    const std::array extremes{big, -big, -big, -big};
    select_routes(extremes, 2, 1, selected);
    near(selected[0].margin(), 2.0 * big);
    near(selected[0].weights()[0], 1.0);
    check(selected[1].ids()[0] == 0);
    near(selected[1].margin(), 0.0);
    select_routes(extremes, 4, 2, std::span{selected}.first(1));
    near(selected[0].weights()[1], 0.0);

    constexpr auto maximum = std::numeric_limits<double>::max();
    const auto normalized = route({7, 2, 11}, {maximum, maximum, 0.0}, maximum);
    near(normalized.weights()[0], 0.5);
    near(normalized.weights()[1], 0.5);
    near(normalized.weights()[2], 0.0);
    near(normalized.margin(), maximum);
    const auto tiny = route({1}, {std::numeric_limits<double>::denorm_min()});
    near(tiny.weights()[0], 1.0);
}
