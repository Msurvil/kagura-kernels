#include "check.hpp"

#include <algorithm>

int main() {
    using namespace remat;
    const Id a[]{0}, b[]{1}, c[]{2}, need[]{3, 3, 4};
    const Node nodes[]{{{}, 22, 44, Kind::pinned}, {a, 4, 8, Kind::pinned},
                       {b, 3, 11}, {c, 8, 2}, {a, 0, 7}, {{}, 600, 8, Kind::pinned}};
    const Backward steps[]{{need}};
    Planner planner({nodes, steps});
    const Id fixed[]{1, 4}, middle[]{1, 2, 4}, direct[]{1, 3, 4};
    auto plan = planner.select(4);
    CHECK(plan.feasible && plan.saved_bytes == 4 && plan.replay_cost == 13);
    CHECK(std::ranges::equal(plan.checkpoints, fixed));
    plan = planner.select(11);
    CHECK(plan.saved_bytes == 7 && plan.replay_cost == 2);
    CHECK(std::ranges::equal(plan.checkpoints, middle));
    plan = planner.select(12);
    CHECK(plan.optimal && plan.saved_bytes == 12 && plan.replay_cost == 0);
    CHECK(std::ranges::equal(plan.checkpoints, direct));
    Instruction program[1]{};
    Value args[3]{};
    CHECK(planner.emit(program, args).peak_replay_bytes == 0);
    CHECK(args[2] == Value{Source::forward, 4});
    plan = planner.select(3);
    CHECK(!plan.feasible && plan.checkpoints.empty());
    CHECK(!planner.emit(program, args).written);
    CHECK(planner.select(7).replay_cost == 2);
    return 0;
}
