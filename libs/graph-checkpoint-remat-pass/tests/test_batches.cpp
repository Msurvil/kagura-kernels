#include "check.hpp"

#include <array>

int main() {
    using namespace remat;
    const Id root[]{0}, twice[]{1, 1};
    const Node nodes[]{{{}, 2, 3}, {root, 3, 5}};
    std::array<Backward, 130> steps{};
    for (Id i = 0; i < steps.size(); ++i) {
        steps[i].needs = i < 64 ? Ids(root) : Ids(twice);
    }
    Planner planner({nodes, steps});
    Instruction code[326]{};
    Value args[262]{};
    auto plan = planner.select(0);
    CHECK(plan.replay_cost == 720 && plan.instruction_count == 326);
    CHECK(plan.operand_count == 262 && planner.emit(code, args).peak_replay_bytes == 5);
    CHECK(code[128].original == 0 && code[129].original == 1);
    CHECK(args[64] == Value{Source::replay, 128});
    CHECK(args[261] == Value{Source::replay, 324} && code[325].original == 129);
    plan = planner.select(3);
    CHECK(plan.replay_cost == 192 && plan.checkpoints.front() == 1);
    CHECK(planner.select(2).replay_cost == 330);
    CHECK(planner.emit(code, args).peak_replay_bytes == 3);
    return 0;
}
