#include "check.hpp"

int main() {
    using ir::DType;
    ir::Graph graph;
    const auto x = graph.input({DType::f32, {2, 3}});
    const auto y = graph.input({DType::f32, {3, 4}});
    const auto z = graph.matmul(x, y);
    const auto result = graph.relu(graph.add(z, z));
    CHECK(x.id == 0 && y.id == 1 && z.id == 2 && result.id == 4);
    CHECK(graph.at(z).op == ir::Op::matmul);
    CHECK(graph.at(z).lhs == x && graph.at(z).rhs == y);
    CHECK(graph.at(result).type == ir::TensorType{DType::f32, {2, 4}});
    graph.output(result);
    graph.output(z);
    graph.output(result);
    ir::verify(graph.view());
    CHECK(graph.view().outputs.size() == 3);
    CHECK(graph.view().outputs[1] == z);

    THROWS(std::out_of_range, graph.relu({5}));
    THROWS(std::out_of_range, graph.mul(x, {}));
    THROWS(std::out_of_range, graph.output({99}));
    THROWS(std::out_of_range, graph.at({}));
    CHECK(graph.view().nodes.size() == 5 && graph.view().outputs.size() == 3);

    graph.clear();
    CHECK(graph.view().nodes.empty() && graph.view().outputs.empty());
    ir::verify(graph.view());
    THROWS(std::out_of_range, graph.at(x));
    CHECK(graph.input({DType::i8}).id == 0);
    return 0;
}
