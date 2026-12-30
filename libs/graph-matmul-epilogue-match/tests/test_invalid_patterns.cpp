#include "graph_matmul_epilogue/matcher.hpp"

#include <cstdlib>
#include <iostream>

namespace test_invalid_patterns {

void require(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "test_invalid_patterns: " << message << '\n';
        std::exit(1);
    }
}

}  // namespace test_invalid_patterns

int main() {
    using namespace graph_matmul_epilogue;
    PatternMatcher matcher;
    Match match{};

    Graph wrong_order(8);
    const auto lhs = wrong_order.add_input();
    const auto rhs = wrong_order.add_input();
    const auto bias_value = wrong_order.add_input();
    const auto matrix = wrong_order.add_matmul(lhs, rhs);
    const auto activation = wrong_order.add_activation(matrix, ActivationKind::Relu);
    const auto bias_after_activation = wrong_order.add_bias_add(activation, bias_value);
    test_invalid_patterns::require(!matcher.try_match(wrong_order, bias_after_activation, match),
                                   "noncanonical stage order is rejected");

    Graph invalid_attributes(8);
    const auto invalid_lhs = invalid_attributes.add_input();
    const auto invalid_rhs = invalid_attributes.add_input();
    const auto invalid_matrix = invalid_attributes.add_matmul(invalid_lhs, invalid_rhs);
    const auto invalid_activation = invalid_attributes.add_activation(invalid_matrix, ActivationKind::None);
    test_invalid_patterns::require(!matcher.try_match(invalid_attributes, invalid_activation, match),
                                   "missing activation kind is rejected");
    const auto invalid_cast = invalid_attributes.add_cast(invalid_matrix, DataType::Unknown);
    test_invalid_patterns::require(!matcher.try_match(invalid_attributes, invalid_cast, match),
                                   "unknown cast type is rejected");

    Graph malformed(5);
    const auto malformed_lhs = malformed.add_input();
    const auto malformed_rhs = malformed.add_input();
    const auto malformed_matrix = malformed.add_matmul(malformed_lhs, malformed_rhs);
    auto* node = malformed.find_mutable(malformed_matrix);
    node->input_count = 1;
    test_invalid_patterns::require(!matcher.try_match(malformed, malformed_matrix, match),
                                   "wrong operand count is rejected");
    test_invalid_patterns::require(!matcher.try_match(malformed, invalid_node, match),
                                   "invalid output is rejected");
    return 0;
}
