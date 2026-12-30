#include "graph_matmul_epilogue/matcher.hpp"

#include <cstdlib>
#include <iostream>

namespace test_boundaries {

void require(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "test_boundaries: " << message << '\n';
        std::exit(1);
    }
}

}  // namespace test_boundaries

int main() {
    using namespace graph_matmul_epilogue;
    Graph graph(16);
    const auto lhs = graph.add_input();
    const auto rhs = graph.add_input();
    const auto bias_value = graph.add_input();
    const auto residual_value = graph.add_input();
    const auto matrix = graph.add_matmul(lhs, rhs);
    const auto bias = graph.add_bias_add(matrix, bias_value);
    const auto activation = graph.add_activation(bias, ActivationKind::Tanh);
    const auto residual = graph.add_residual_add(activation, residual_value);
    const auto cast = graph.add_cast(residual, DataType::I8);
    PatternMatcher matcher;
    Match match{};
    test_boundaries::require(matcher.try_match(graph, matrix, match) && match.stage_count == 0U,
                             "bare matrix is the zero-stage boundary");
    test_boundaries::require(matcher.try_match(graph, cast, match) && match.stage_count == 4U,
                             "four-stage epilogue is accepted");
    test_boundaries::require(!matcher.try_match(graph, invalid_node, match),
                             "maximum invalid ID is safely rejected");

    auto* cast_node = graph.find_mutable(cast);
    cast_node->input_count = 2;
    test_boundaries::require(!matcher.try_match(graph, cast, match),
                             "excess cast operands are rejected");
    cast_node->input_count = 1;
    cast_node->inputs[0] = cast;
    test_boundaries::require(!matcher.try_match(graph, cast, match), "cycles terminate safely");
    return 0;
}
