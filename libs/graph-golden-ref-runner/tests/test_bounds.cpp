#include "test.hpp"

int main() {
    using gg::Op;
    using gg::Program;
    THROWS_AS(std::invalid_argument, Program({1, {}, {}}));
    THROWS_AS(std::invalid_argument, Program({1, {}, {1}}));
    THROWS_AS(std::invalid_argument, Program({1, {{Op::relu, {1}}}, {0}}));
    THROWS_AS(std::invalid_argument, Program({1, {{Op::mul_add, {0, 0, 2}}}, {1}}));
    THROWS_AS(std::invalid_argument, Program({1, {{static_cast<Op>(42)}}, {1}}));
    THROWS_AS(std::invalid_argument, Program({1, {}, {0}}, static_cast<gg::Fusion>(2)));
    THROWS_AS(std::length_error, Program({gg::npos, {{Op::relu, {0}}}, {0}}));

    const Program p({1, {{Op::relu, {0}}}, {1}});
    const Program more_inputs({2, {}, {0}}), more_outputs({1, {}, {0, 0}});
    THROWS_AS(std::invalid_argument, gg::workspace_size(p, more_inputs, 1));
    THROWS_AS(std::invalid_argument, gg::workspace_size(p, more_outputs, 1));
    THROWS_AS(std::invalid_argument, p.workspace_size(0));
    THROWS_AS(std::length_error, p.workspace_size(gg::npos));
    THROWS_AS(std::length_error, gg::workspace_size(p, p, gg::npos / sizeof(float)));
    THROWS_AS(std::length_error, more_inputs.workspace_size(gg::npos / sizeof(float)));

    float x[]{1, 2}, work[4]{};
    gg::Report reports[1]{};
    THROWS_AS(std::invalid_argument, gg::compare({}, {}));
    THROWS_AS(std::invalid_argument, gg::compare(x, work));
    THROWS_AS(std::invalid_argument, p.evaluate(1, x, work));
    THROWS_AS(std::invalid_argument, p.evaluate(3, x, work));
    THROWS_AS(std::invalid_argument, p.evaluate(2, x, {}));
    THROWS_AS(std::invalid_argument, p.evaluate(2, x, x));
    THROWS_AS(std::invalid_argument, p.evaluate(2, std::span{work}.first(2),
                                              std::span{work}.subspan(1)));
    THROWS_AS(std::invalid_argument, gg::check(p, p, 2, x, work, {}));
    THROWS_AS(std::invalid_argument, gg::check(p, p, 2, x, std::span{work}.first(3), reports));
    CHECK(p.evaluate(2, std::span{work}.first(2), std::span{work}.last(2))[0].size() == 2);
    return 0;
}
