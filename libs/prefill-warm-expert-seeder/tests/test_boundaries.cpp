#include "check.hpp"
#include "warm_seeder/replay.hpp"

#include <array>
#include <limits>

namespace ws = warm_seeder;

int main() {
    const auto flat = ws::Weighting::uniform();
    const auto nan = std::numeric_limits<float>::quiet_NaN();
    const auto inf = std::numeric_limits<float>::infinity();
    for (auto value : {-1.0f, nan, inf}) {
        CHECK(test::throws([&] { ws::Weighting::exponential(value); }));
        CHECK(test::throws([&] { ws::Weighting::linear_tail(1, value); }));
        CHECK(test::throws([&] { ws::Weighting::dual_window(1, value, 1, 1); }));
        CHECK(test::throws([&] { ws::Weighting::dual_window(1, 1, 1, value); }));
    }
    CHECK(test::throws([] { ws::Weighting::exponential(0); }));
    CHECK(test::throws([] { ws::Weighting::linear_tail(0, 3); }));
    CHECK(test::throws([] { ws::Weighting::linear_tail(1, 0.5f); }));
    CHECK(test::throws([] { ws::Weighting::dual_window(0, 1, 0, 2); }));
    CHECK(test::throws([&] { ws::Histogram(0, 1, 1, flat); }));
    CHECK(test::throws([&] { ws::Histogram(1, 0, 1, flat); }));
    CHECK(test::throws<std::length_error>([&] {
        ws::Histogram(std::numeric_limits<std::size_t>::max(), 2, 1, flat);
    }));
    if constexpr (sizeof(std::size_t) > sizeof(ws::ExpertId)) {
        CHECK(test::throws([&] {
            ws::Histogram(1, std::numeric_limits<std::size_t>::max(), 1, flat);
        }));
    }
    ws::Histogram histogram(1, 3, 0, flat);
    CHECK(!histogram.add(0, {0, {}, {}}));
    CHECK(test::throws<std::out_of_range>([&] { histogram.utility(1); }));
    CHECK(test::throws<std::out_of_range>([&] { histogram.frequency(1); }));
    CHECK(test::throws<std::out_of_range>([&] { histogram.token_weight(0); }));
    CHECK(test::throws([] { ws::WarmSeeder(0, {{}}); }));
    CHECK(test::throws([] { ws::WarmSeeder(2, {}); }));
    CHECK(test::throws([] { ws::WarmSeeder(3, {{2, 1, {}}}); }));
    CHECK(test::throws([] { ws::WarmSeeder(3, {{3, 3, {0}}}); }));
    CHECK(test::throws([] { ws::WarmSeeder(3, {{0, 2, {1, 1}}}); }));
    CHECK(test::throws([] { ws::WarmSeeder(3, {{0, 2, {3}}}); }));
    const ws::WarmSeeder seeder(3, {{0, 2, {1}}});
    CHECK(test::throws([&] { seeder.global(ws::Histogram(1, 2, 0, flat), 1); }));
    CHECK(test::throws([&] { seeder.global(ws::Histogram(2, 3, 0, flat), 1); }));
    CHECK(test::throws([&] { seeder.global(histogram, 0, static_cast<ws::Ranking>(5)); }));
    CHECK(seeder.global(histogram, 3) == ws::SeedPlan{{0, 2}});

    const auto invalid = [&](const ws::SeedPlan& plan, ws::DecodeTrace trace,
                             ws::SteadyState steady = {}) {
        return test::throws([&] { ws::replay(seeder, histogram, plan, trace, steady); });
    };
    const std::array<ws::ExpertId, 2> ids{0, 2}, duplicate{0, 0}, bad{2, 3};
    const ws::DecodeTrace valid{2, ids};
    CHECK(invalid({}, valid));
    CHECK(invalid({{3}}, valid));
    CHECK(invalid({{1}}, valid));
    CHECK(invalid({{0, 0}}, valid));
    CHECK(invalid({{0, 2, 0}}, valid));
    CHECK(invalid({{}}, {0, {}}));
    CHECK(invalid({{}}, {4, {}}));
    CHECK(invalid({{}}, {3, ids}));
    CHECK(invalid({{}}, {2, duplicate}));
    CHECK(invalid({{}}, {2, bad}));
    CHECK(invalid({{}}, valid, {nan, 1}));
    CHECK(invalid({{}}, valid, {-0.01, 1}));
    CHECK(invalid({{}}, valid, {1.1, 1}));
    CHECK(invalid({{}}, valid, {0.9, 0}));
}
