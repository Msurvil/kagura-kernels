#include "check.hpp"

#include <algorithm>

int main() {
    using namespace remat;
    const Id prev[]{0}, need[]{1, 2, 3};
    const Node nodes[]{{{}, 1, 100}, {prev, 4, 1}, {{}, 1, 0}, {{}, 6, 0}};
    const Backward steps[]{{need}};
    Planner planner({nodes, steps});
    const Id expected[]{1, 2};
    for (int round = 0; round < 10; ++round) {
        const auto plan = planner.select(5, 0);
        CHECK(!plan.optimal && plan.saved_bytes == 5 && plan.instruction_count == 2);
        CHECK(std::ranges::equal(plan.checkpoints, expected));
        CHECK(planner.select(11, 0).optimal);
    }

    // Ratios differ by less than double precision. Their products exceed 64 bits.
    constexpr Amount scale = Amount{1} << 62;
    const Id both[]{0, 1};
    const Backward compare[]{{both}};
    const Node close[]{{{}, scale, scale - 1}, {{}, scale + 1, scale}};
    Planner precise({close, compare});
    CHECK(precise.select(scale + 1, 0).checkpoints.front() == 1);
    const Node equal[]{{{}, 2, 1}, {{}, 2, 1}};
    Planner tied({equal, compare});
    CHECK(tied.select(2, 0).checkpoints.front() == 0);
    CHECK(tied.select(2).checkpoints.front() == 0);

    // Only two of these 80 stages fit a one-byte budget. The same graph
    // exercises the default greedy path when the budget grows to two.
    Node chain[80]{};
    Id links[80]{};
    for (Id i = 0; i < 80; ++i) {
        links[i] = i;
        chain[i].bytes = i == 17 || i == 71 ? 1 : 2;
        if (i != 0) {
            chain[i].inputs = Ids(links + i - 1, 1);
        }
    }
    chain[79].bytes = 3;
    const Backward last[]{{Ids(links + 79, 1)}};
    Planner deep({chain, last});
    auto plan = deep.select(1);
    CHECK(plan.optimal && plan.checkpoints.front() == 71 && plan.replay_cost == 8);
    Instruction code[9]{};
    Value args[9]{};
    CHECK(deep.emit(code, args).peak_replay_bytes == 5);
    CHECK(args[0] == Value{Source::forward, 71} && code[7].original == 79);
    plan = deep.select(2);
    CHECK(!plan.optimal && plan.checkpoints.front() == 78 && plan.replay_cost == 1);
    CHECK(deep.emit(code, args).peak_replay_bytes == 3);
    return 0;
}
