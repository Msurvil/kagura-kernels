#include "test.hpp"

int main() {
    using gg::Op;
    constexpr auto fuse = gg::Fusion::enabled;
    gg::Graph graph{2, {
        {Op::mul, {0, 1}}, {Op::add, {0, 2}}, {Op::relu, {3}}, {Op::sub, {2, 0}}
    }, {4}};
    const gg::Program plain(graph), fused(graph, fuse);
    CHECK(plain.instruction_count() == 3 && fused.instruction_count() == 1);
    CHECK(plain.workspace_size(17) == 17 && fused.workspace_size(17) == 17);
    const float inputs[]{2, 3};
    float work[3]{};
    CHECK(fused.evaluate(1, inputs, work)[0][0] == 8);

    // Retaining the product prevents contraction, but the last two ops still fuse.
    graph.outputs.push_back(2);
    const gg::Program pinned(graph, fuse);
    CHECK(pinned.instruction_count() == 2 && pinned.workspace_size(1) == 2);
    const auto out = pinned.evaluate(1, inputs, work);
    CHECK(out[0][0] == 8 && out[1][0] == 6);
    graph.outputs = {4, 5};
    const gg::Program branch(graph, fuse);
    CHECK(branch.instruction_count() == 3 && branch.workspace_size(1) == 2);
    CHECK(branch.evaluate(1, inputs, work)[1][0] == 4);

    graph.nodes[1].args = {2, 2};
    graph.outputs = {4};
    const gg::Program repeated(graph, fuse);
    CHECK(repeated.instruction_count() == 2 && repeated.workspace_size(1) == 1);
    CHECK(repeated.evaluate(1, inputs, work)[0][0] == 12);
    return 0;
}
