#include "graph_matmul_epilogue/matcher.hpp"

#include <cstdlib>
#include <iostream>

namespace test_matcher {

void require(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "test_matcher: " << message << '\n';
        std::exit(1);
    }
}

}  // namespace test_matcher

int main() {
    using namespace graph_matmul_epilogue;
    Graph graph(12);
    const auto lhs = graph.add_input();
    const auto rhs = graph.add_input();
    const auto bias_value = graph.add_input();
    const auto residual_value = graph.add_input();
    const auto matrix = graph.add_matmul(lhs, rhs);
    const auto bias = graph.add_bias_add(matrix, bias_value);
    const auto activation = graph.add_activation(bias, ActivationKind::Gelu);
    const auto residual = graph.add_residual_add(activation, residual_value);
    const auto cast = graph.add_cast(residual, DataType::BF16);

    PatternMatcher matcher;
    Match match{};
    test_matcher::require(matcher.try_match(graph, cast, match), "full chain matches");
    test_matcher::require(match.valid && match.output == cast && match.matmul == matrix,
                          "match endpoints are recorded");
    test_matcher::require(match.has_bias() && match.bias_value == bias_value,
                          "bias operand is recorded");
    test_matcher::require(match.has_activation() && match.activation_kind == ActivationKind::Gelu,
                          "activation metadata is recorded");
    test_matcher::require(match.has_residual() && match.residual_value == residual_value,
                          "residual operand is recorded");
    test_matcher::require(match.has_cast() && match.cast_type == DataType::BF16,
                          "cast metadata is recorded");
    test_matcher::require(match.stage_count == 4U, "all epilogue stages are counted");
    test_matcher::require(matcher.is_match(graph, matrix), "bare matrix multiply matches");
    test_matcher::require(matcher.is_match(graph, bias), "bias suffix matches");
    test_matcher::require(matcher.is_match(graph, activation), "activation suffix matches");
    test_matcher::require(matcher.is_match(graph, residual), "residual suffix matches");

    Graph optional(10);
    const auto optional_lhs = optional.add_input();
    const auto optional_rhs = optional.add_input();
    const auto optional_residual_value = optional.add_input();
    const auto optional_matrix = optional.add_matmul(optional_lhs, optional_rhs);
    const auto optional_activation = optional.add_activation(optional_matrix, ActivationKind::Silu);
    const auto optional_cast = optional.add_cast(optional_activation, DataType::F32);
    Match optional_match{};
    test_matcher::require(matcher.try_match(optional, optional_cast, optional_match) &&
                              optional_match.stage_count == 2U && optional_match.has_activation() &&
                              optional_match.has_cast(),
                          "nonadjacent optional stages match");
    const auto optional_residual = optional.add_residual_add(optional_matrix, optional_residual_value);
    test_matcher::require(matcher.try_match(optional, optional_residual, optional_match) &&
                              optional_match.stage_count == 1U && optional_match.has_residual(),
                          "residual-only suffix matches");
    return 0;
}
