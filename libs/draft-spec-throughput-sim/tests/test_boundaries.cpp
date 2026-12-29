#include "check.hpp"
#include "spec_sim/optimizer.hpp"

#include <limits>

int main() {
    constexpr double inf = std::numeric_limits<double>::infinity();
    constexpr double nan_value = std::numeric_limits<double>::quiet_NaN();
    spec_sim::VerifyLatency verify[]{{1}, {2}};
    spec_sim::DraftLatency draft[]{{10, 1}};
    spec_sim::Hardware hw{{1000, 100, 10, 100, 100, 3}, verify, draft};
    for (const double a : {-1e-12, 1.00001, nan_value, inf}) {
        CHECK(check::throws([&] { (void)spec_sim::Model(hw, {1, 1, 1, 1, 1, 1, 1, a}); }));
    }
    for (const double cost : {-1.0, inf, nan_value}) {
        auto invalid = [&] { (void)spec_sim::Model(hw, {}); };
        verify[1].base_us = cost;
        CHECK(check::throws(invalid));
        verify[1] = {2, cost};
        CHECK(check::throws(invalid));
        verify[1] = {2};
        draft[0].step_us = cost;
        CHECK(check::throws(invalid));
        draft[0] = {10, cost};
        CHECK(check::throws(invalid));
        draft[0] = {10};
    }
    verify[0] = {0};
    CHECK(check::throws([&] { (void)spec_sim::Model(hw, {}); }));
    verify[0] = {1};
    const spec_sim::Memory invalid_memory[]{
        {100, 101, 0, 1, 1}, {100, 0, 0, 0, 1}, {100, 0, 0, 1, 0},
        {100, 0, 0, 10, 1, 11}, {100, 0, 0, 10, 1, 5, 4}
    };
    for (const auto& memory : invalid_memory) {
        CHECK(check::throws([&] { (void)spec_sim::Model({memory, verify, draft}, {}); }));
    }
    draft[0].step_us = std::numeric_limits<double>::max();
    hw.axis = spec_sim::VerifyAxis::width;
    CHECK(check::throws<std::overflow_error>([&] {
        (void)spec_sim::Model(hw, {}).evaluate({1, 1}, 0);
    }));

    hw.draft = {};
    const spec_sim::Tree grid[]{{1}};
    const auto result = spec_sim::optimize(spec_sim::Model(hw, {1}), grid);
    CHECK(result.best.tree.depth() == 0);
    CHECK(result.coordinate_rounds == 0);
    hw.verify = {};
    CHECK(check::throws([&] { (void)spec_sim::Model(hw, {}); }));
}
