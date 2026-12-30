#include "check.hpp"

#include <algorithm>

int main() {
    using namespace remat;
    const Id root[]{0}, trunk[]{1}, join[]{2, 3, 2}, first[]{4, 2, 4, 0}, second[]{3};
    const Node nodes[]{{{}, 99, 0, Kind::input}, {root, 2, 5}, {trunk, 3, 7},
                       {trunk, 5, 11}, {join, 7, 13}};
    const Backward steps[]{{first}, {second}, {}};
    Planner planner({nodes, steps});
    const auto choice = planner.select(0);
    CHECK(choice.feasible && choice.optimal && choice.checkpoints.empty());
    CHECK(choice.replay_cost == 52 && choice.instruction_count == 9);
    CHECK(choice.operand_count == 13);
    Instruction program[9]{};
    Value args[13]{};
    const auto result = planner.emit(program, args);
    CHECK(result.written && !result.peak_overflow && result.peak_replay_bytes == 15);
    using enum Code;
    const Instruction expected[]{
        {replay, 1, 0, 1, 2}, {replay, 2, 1, 1, 4}, {replay, 3, 2, 1, 3},
        {replay, 4, 3, 3, 4}, {backward, 0, 6, 4, 4}, {replay, 1, 10, 1, 6},
        {replay, 3, 11, 1, 7}, {backward, 1, 12, 1, 7}, {backward, 2, 13, 0, 8}};
    constexpr auto f = Source::forward, r = Source::replay;
    const Value values[]{{f, 0}, {r, 0}, {r, 0}, {r, 1}, {r, 2}, {r, 1}, {r, 3},
                         {r, 1}, {r, 3}, {f, 0}, {f, 0}, {r, 5}, {r, 6}};
    CHECK(std::ranges::equal(program, expected));
    CHECK(std::ranges::equal(args, values));
    const auto cut = planner.select(2);
    CHECK(cut.saved_bytes == 2 && cut.replay_cost == 42 && cut.instruction_count == 7);
    CHECK(planner.emit(program, args).written);
    CHECK(args[0] == Value{f, 1} && args[1] == Value{f, 1});
    CHECK(program[4].original == 3 && args[9] == Value{f, 1});
    return 0;
}
