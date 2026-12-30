#include "graph_matmul_epilogue/ir.hpp"

#include <cstdlib>
#include <iostream>

namespace test_ir {

void require(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "test_ir: " << message << '\n';
        std::exit(1);
    }
}

}  // namespace test_ir

int main() {
    graph_matmul_epilogue::Graph graph(8);
    const auto lhs = graph.add_input();
    const auto rhs = graph.add_input();
    const auto matrix = graph.add_matmul(lhs, rhs);
    const auto bias = graph.add_input();
    const auto biased = graph.add_bias_add(matrix, bias);

    test_ir::require(graph.size() == 5, "node count is stable");
    test_ir::require(graph.contains(matrix), "matrix node is present");
    test_ir::require(graph.find(biased) != nullptr, "bias node can be found");
    test_ir::require(graph.use_count(matrix) == 1U, "matrix use count tracks consumers");
    test_ir::require(graph.use_count(lhs) == 1U && graph.use_count(rhs) == 1U,
                     "matrix inputs have one consumer");
    test_ir::require(graph.find(graph_matmul_epilogue::invalid_node) == nullptr,
                     "invalid IDs are rejected");
    test_ir::require(graph.add_matmul(graph_matmul_epilogue::invalid_node, rhs) ==
                         graph_matmul_epilogue::invalid_node,
                     "invalid operands do not append nodes");
    return 0;
}
