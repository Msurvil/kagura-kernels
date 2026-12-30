#include "check.hpp"

#include <limits>
#include <stdexcept>

int main() {
    using namespace remat;
    constexpr auto limit = std::numeric_limits<Amount>::max();
    const Id both[]{0, 1};
    const Backward steps[]{{both}};
    const Node nodes[]{{{}, limit, limit - 1}, {{}, 1, 1}};
    Planner planner({nodes, steps});
    Instruction code[3]{};
    Value args[2]{};
    CHECK(planner.select(0).replay_cost == limit);
    const auto result = planner.emit(code, args);
    CHECK(result.written && result.peak_overflow && result.peak_replay_bytes == limit);
    CHECK(planner.select(1).replay_cost == limit - 1);
    CHECK(!planner.emit(code, args).peak_overflow);
    const auto plan = planner.select(limit);
    CHECK(plan.saved_bytes == limit && plan.replay_cost == 1 && plan.checkpoints.size() == 1);

    const Node pins[]{{{}, limit, 0, Kind::pinned}, {{}, 1, 0, Kind::pinned}};
    Planner pinned({pins, steps});
    CHECK(!pinned.select(limit).feasible);
    const Node expensive[]{{{}, 1, limit}, {{}, 1, 1}};
    bool threw = false;
    try {
        Planner invalid({expensive, steps});
    } catch (const std::overflow_error&) {
        threw = true;
    }
    CHECK(threw);
    return 0;
}
