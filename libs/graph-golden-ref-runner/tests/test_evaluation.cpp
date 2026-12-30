#include "test.hpp"

#include <algorithm>

int main() {
    using gg::Op;
    const gg::Graph graph{2, {
        gg::Node::constant(2), {Op::sub, {0, 1}}, {Op::mul, {3, 2}},
        {Op::add, {4, 1}}, {Op::relu, {5}}
    }, {6, 3, 1, 3}};
    const gg::Program program(graph);
    const float inputs[]{-3, 0, 3, 1, -1, 2};
    const float expected[]{0, 1, 4}, differences[]{-4, 1, 1};
    CHECK(program.workspace_size(3) == 6);
    float storage[]{42, 0, 0, 0, 0, 0, 0, 17};
    const auto out = program.evaluate(3, inputs, std::span{storage}.subspan(1));
    CHECK(storage[0] == 42 && storage[7] == 17 && out.size() == 4);
    CHECK(std::ranges::equal(out[0], expected));
    CHECK(std::ranges::equal(out[1], differences));
    CHECK(out[2].data() == inputs + 3 && out[3].data() == out[1].data());
    THROWS_AS(std::out_of_range, out[4]);

    const gg::Program direct({2, {}, {1, 0}});
    CHECK(direct.workspace_size(3) == 0);
    CHECK(direct.evaluate(3, inputs, {})[1].data() == inputs);
    const gg::Program literal({0, {gg::Node::constant(-0.25f)}, {0}});
    const auto filled = literal.evaluate(8, {}, storage);
    CHECK(std::ranges::all_of(filled[0], [](float x) { return x == -0.25f; }));
    return 0;
}
