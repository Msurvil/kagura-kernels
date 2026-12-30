#include "check.hpp"

#include <algorithm>

int main() {
    using ir::Op;
    const ir::TensorType t{ir::DType::i32};
    ir::Node nodes[]{
        {Op::mul, t, {3}, {2}}, {Op::input, t}, {Op::add, t, {1}, {1}},
        {Op::relu, t, {2}}, {Op::relu, t, {1}}, {Op::input, t}
    };
    const ir::Value outputs[]{{0}, {3}};
    const ir::GraphView view{nodes, outputs};
    ir::check_types(view);
    THROWS(std::invalid_argument, ir::verify(view));
    ir::Workspace work;
    const ir::Value expected[]{{1}, {5}, {2}, {3}, {0}, {4}};
    CHECK(std::ranges::equal(work.topological_sort(view), expected));

    nodes[4].lhs = {4}; // cycle outside the output subgraph
    THROWS(std::invalid_argument, work.topological_sort(view));
    nodes[4].lhs = {1};
    nodes[3].lhs = {0}; // back edge on the active path
    std::string text = "unchanged";
    THROWS(std::invalid_argument, work.serialize(view, text));
    CHECK(text == "unchanged");
    nodes[3].lhs = {2};
    CHECK(std::ranges::equal(work.topological_sort(view), expected));
    CHECK(work.topological_sort({}).empty());
    return 0;
}
