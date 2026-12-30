#include "check.hpp"

#include <stdexcept>

namespace test {
bool rejects(remat::Graph graph) {
    try {
        remat::Planner planner(graph);
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}
}  // namespace test

int main() {
    using namespace remat;
    const Id self[]{0}, later[]{1};
    const Node loop[]{{self}}, future[]{{later}, {}}, external[]{{}, {self, 0, 0, Kind::input}};
    const Node unknown[]{{{}, 1, 1, static_cast<Kind>(91)}}, valid[]{{{}, 1, 1}};
    const Backward invalid[]{{later}}, steps[]{{self}};
    CHECK(test::rejects({loop, {}}) && test::rejects({future, {}}));
    CHECK(test::rejects({external, {}}) && test::rejects({unknown, {}}));
    CHECK(test::rejects({valid, invalid}));

    Planner planner({valid, steps});
    Instruction program[2]{{Code::backward, 77}};
    Value args[1]{{Source::forward, 88}};
    CHECK(!planner.emit(program, args).written);
    CHECK(planner.select(0).feasible);
    CHECK(!planner.emit(std::span(program).first(1), args).written);
    CHECK(!planner.emit(program, {}).written);
    CHECK(program[0].original == 77 && args[0].index == 88);
    CHECK(planner.emit(program, args).written);
    Planner empty({{}, {}});
    CHECK(empty.select(0).instruction_count == 0 && empty.emit({}, {}).written);
    return 0;
}
