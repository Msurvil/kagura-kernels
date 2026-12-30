#include "check.hpp"

#include <algorithm>
#include <array>
#include <bit>

int main() {
    using namespace remat;
    // Multiplication DAG for x^8, including a repeated operand and fan-out.
    const Id square[]{0, 0}, cube[]{1, 0}, fifth[]{2, 1}, eighth[]{3, 2};
    const Node nodes[]{{{}, 8, 0, Kind::input}, {square, 8}, {cube, 8},
                       {fifth, 8}, {eighth, 8}};
    const Backward steps[]{{eighth}, {fifth}, {cube}, {square}};
    Planner planner({nodes, steps});
    Instruction program[20]{};
    Value args[40]{};
    for (Amount budget = 0; budget <= 24; ++budget) {
        const auto plan = planner.select(budget);
        CHECK(planner.emit(program, args).written);
        for (int sample = -8; sample <= 8; ++sample) {
            const double x = sample / 8.0;
            std::array<double, 5> tape{x}, gradient{0, 0, 0, 0, 1};
            std::array<double, 20> scratch{};
            for (Id i = 1; i < tape.size(); ++i) {
                tape[i] = tape[nodes[i].inputs[0]] * tape[nodes[i].inputs[1]];
            }
            for (Id pc = 0; pc < plan.instruction_count; ++pc) {
                const auto inst = program[pc];
                CHECK(inst.operand_count == 2);
                const auto read = [&](Value arg) {
                    if (arg.source == Source::replay) {
                        CHECK(arg.index < pc && program[arg.index].last_use >= pc);
                        return scratch.at(arg.index);
                    }
                    CHECK(arg.index == 0 || std::ranges::find(plan.checkpoints, arg.index)
                                                != plan.checkpoints.end());
                    return tape.at(arg.index);
                };
                const double a = read(args[inst.first_operand]);
                const double b = read(args[inst.first_operand + 1]);
                if (inst.code == Code::replay) {
                    scratch[pc] = a * b;
                    CHECK(scratch[pc] == tape.at(inst.original));
                } else {
                    const Id output = 4 - inst.original;
                    const auto inputs = nodes[output].inputs;
                    gradient[inputs[0]] += gradient[output] * b;
                    gradient[inputs[1]] += gradient[output] * a;
                }
            }
            const double derivative = 8 * x * x * x * x * x * x * x;
            CHECK(std::bit_cast<Amount>(gradient[0]) == std::bit_cast<Amount>(derivative));
        }
    }
    return 0;
}
