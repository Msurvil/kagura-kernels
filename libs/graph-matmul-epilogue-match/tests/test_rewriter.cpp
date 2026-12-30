#include "graph_matmul_epilogue/rewriter.hpp"

#include <cstdlib>
#include <iostream>

namespace test_rewriter {

void require(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "test_rewriter: " << message << '\n';
        std::exit(1);
    }
}

}  // namespace test_rewriter

int main() {
    using namespace graph_matmul_epilogue;
    Graph graph(12);
    const auto lhs = graph.add_input();
    const auto rhs = graph.add_input();
    const auto bias_value = graph.add_input();
    const auto residual_value = graph.add_input();
    const auto matrix = graph.add_matmul(lhs, rhs);
    const auto bias = graph.add_bias_add(matrix, bias_value);
    const auto activation = graph.add_activation(bias, ActivationKind::Relu);
    const auto residual = graph.add_residual_add(activation, residual_value);
    const auto output = graph.add_cast(residual, DataType::F16);

    EpilogueRewriter rewriter;
    RewriteResult result{};
    test_rewriter::require(rewriter.fuse(graph, output, result), "full chain is rewritten");
    test_rewriter::require(result.changed && result.fused_node == output, "rewrite result is populated");
    const Node* fused = graph.find(output);
    test_rewriter::require(fused != nullptr && fused->opcode == OpCode::FusedMatMul,
                           "output becomes a fused matrix multiply");
    test_rewriter::require(fused->fused_matmul_source == matrix && fused->bias_source == bias_value &&
                               fused->residual_source == residual_value,
                           "fused sources are retained");
    test_rewriter::require(fused->activation == ActivationKind::Relu && fused->cast_type == DataType::F16,
                           "fused attributes are retained");
    test_rewriter::require(graph.find(bias)->opcode == OpCode::Dead &&
                               graph.find(activation)->opcode == OpCode::Dead &&
                               graph.find(residual)->opcode == OpCode::Dead &&
                               graph.find(matrix)->opcode == OpCode::Dead,
                           "consumed chain nodes are marked dead");

    Graph shared(8);
    const auto shared_lhs = shared.add_input();
    const auto shared_rhs = shared.add_input();
    const auto shared_bias_value = shared.add_input();
    const auto shared_matrix = shared.add_matmul(shared_lhs, shared_rhs);
    const auto shared_bias = shared.add_bias_add(shared_matrix, shared_bias_value);
    const auto shared_activation = shared.add_activation(shared_bias, ActivationKind::Silu);
    const auto unused_consumer = shared.add_cast(shared_bias, DataType::F16);
    (void)unused_consumer;
    RewriteResult rejected{};
    test_rewriter::require(!rewriter.fuse(shared, shared_activation, rejected),
                           "shared epilogue is not rewritten");

    Graph residual_only(8);
    const auto residual_lhs = residual_only.add_input();
    const auto residual_rhs = residual_only.add_input();
    const auto residual_value_only = residual_only.add_input();
    const auto residual_matrix = residual_only.add_matmul(residual_lhs, residual_rhs);
    const auto residual_output = residual_only.add_residual_add(residual_matrix, residual_value_only);
    RewriteResult residual_result{};
    test_rewriter::require(rewriter.fuse(residual_only, residual_output, residual_result),
                           "residual-only chain is rewritten");
    const Node* residual_fused = residual_only.find(residual_output);
    test_rewriter::require(residual_fused != nullptr && residual_fused->input_count == 3U &&
                               residual_fused->inputs[2] == residual_value_only &&
                               residual_fused->residual_source == residual_value_only,
                           "residual operand is packed without a gap");

    Graph shared_matrix_graph(8);
    const auto shared_matrix_lhs = shared_matrix_graph.add_input();
    const auto shared_matrix_rhs = shared_matrix_graph.add_input();
    const auto shared_matrix_bias_value = shared_matrix_graph.add_input();
    const auto shared_matrix_id = shared_matrix_graph.add_matmul(shared_matrix_lhs, shared_matrix_rhs);
    const auto shared_matrix_bias = shared_matrix_graph.add_bias_add(shared_matrix_id, shared_matrix_bias_value);
    const auto shared_matrix_output = shared_matrix_graph.add_cast(shared_matrix_bias, DataType::F16);
    const auto second_matrix_consumer = shared_matrix_graph.add_cast(shared_matrix_id, DataType::BF16);
    (void)second_matrix_consumer;
    RewriteResult shared_matrix_result{};
    test_rewriter::require(!rewriter.fuse(shared_matrix_graph, shared_matrix_output, shared_matrix_result),
                           "shared matrix producer is not rewritten");
    return 0;
}
