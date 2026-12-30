#include "graph_matmul_epilogue/ir.hpp"

#include <array>
#include <limits>

namespace graph_matmul_epilogue {

Graph::Graph(std::size_t expected_nodes) {
    reserve(expected_nodes);
}

void Graph::reserve(std::size_t expected_nodes) {
    nodes_.reserve(expected_nodes);
    use_counts_.reserve(expected_nodes);
}

bool Graph::contains(NodeId id) const noexcept {
    return static_cast<std::size_t>(id) < nodes_.size();
}

const Node* Graph::find(NodeId id) const noexcept {
    return contains(id) ? &nodes_[static_cast<std::size_t>(id)] : nullptr;
}

Node* Graph::find_mutable(NodeId id) noexcept {
    return contains(id) ? &nodes_[static_cast<std::size_t>(id)] : nullptr;
}

std::size_t Graph::size() const noexcept {
    return nodes_.size();
}

std::uint32_t Graph::use_count(NodeId id) const noexcept {
    return contains(id) ? use_counts_[static_cast<std::size_t>(id)] : 0U;
}

bool Graph::inputs_are_valid(const std::array<NodeId, 4>& inputs,
                             std::uint8_t input_count) const noexcept {
    if (input_count > inputs.size()) {
        return false;
    }
    for (std::uint8_t index = 0; index < input_count; ++index) {
        if (!contains(inputs[index])) {
            return false;
        }
    }
    return true;
}

NodeId Graph::append_node(OpCode opcode, const std::array<NodeId, 4>& inputs,
                          std::uint8_t input_count) {
    if (!inputs_are_valid(inputs, input_count) ||
        nodes_.size() >= static_cast<std::size_t>(invalid_node)) {
        return invalid_node;
    }
    const NodeId id = static_cast<NodeId>(nodes_.size());
    Node node{};
    node.id = id;
    node.opcode = opcode;
    node.inputs = inputs;
    node.input_count = input_count;
    nodes_.push_back(node);
    use_counts_.push_back(0U);
    for (std::uint8_t index = 0; index < input_count; ++index) {
        ++use_counts_[static_cast<std::size_t>(inputs[index])];
    }
    return id;
}

NodeId Graph::add_input() {
    return append_node(OpCode::Input, {}, 0);
}

NodeId Graph::add_matmul(NodeId lhs, NodeId rhs) {
    return append_node(OpCode::MatMul, {lhs, rhs, invalid_node, invalid_node}, 2);
}

NodeId Graph::add_bias_add(NodeId value, NodeId bias) {
    return append_node(OpCode::BiasAdd, {value, bias, invalid_node, invalid_node}, 2);
}

NodeId Graph::add_activation(NodeId value, ActivationKind kind) {
    const NodeId id = append_node(OpCode::Activation, {value, invalid_node, invalid_node, invalid_node}, 1);
    if (id != invalid_node) {
        nodes_[static_cast<std::size_t>(id)].activation = kind;
    }
    return id;
}

NodeId Graph::add_residual_add(NodeId value, NodeId residual) {
    return append_node(OpCode::ResidualAdd, {value, residual, invalid_node, invalid_node}, 2);
}

NodeId Graph::add_cast(NodeId value, DataType type) {
    const NodeId id = append_node(OpCode::Cast, {value, invalid_node, invalid_node, invalid_node}, 1);
    if (id != invalid_node) {
        nodes_[static_cast<std::size_t>(id)].cast_type = type;
    }
    return id;
}

void Graph::mark_dead(NodeId id) noexcept {
    Node* node = find_mutable(id);
    if (node == nullptr) {
        return;
    }
    node->opcode = OpCode::Dead;
    node->input_count = 0;
    node->inputs = {invalid_node, invalid_node, invalid_node, invalid_node};
    node->activation = ActivationKind::None;
    node->cast_type = DataType::Unknown;
    node->bias_source = invalid_node;
    node->residual_source = invalid_node;
    node->fused_matmul_source = invalid_node;
}

bool Graph::replace_with_fused(const Match& match) noexcept {
    if (!match.valid || !contains(match.output) || !contains(match.matmul)) {
        return false;
    }
    const Node* matmul = find(match.matmul);
    Node* output = find_mutable(match.output);
    if (matmul == nullptr || output == nullptr || matmul->opcode != OpCode::MatMul ||
        matmul->input_count != 2 || !contains(matmul->inputs[0]) || !contains(matmul->inputs[1])) {
        return false;
    }
    if ((match.has_bias() && !contains(match.bias_value)) ||
        (match.has_residual() && !contains(match.residual_value))) {
        return false;
    }

    std::array<NodeId, 4> fused_inputs{matmul->inputs[0], matmul->inputs[1], invalid_node,
                                       invalid_node};
    std::uint8_t fused_input_count = 2;
    if (match.has_bias()) {
        fused_inputs[fused_input_count++] = match.bias_value;
    }
    if (match.has_residual()) {
        fused_inputs[fused_input_count++] = match.residual_value;
    }
    output->opcode = OpCode::FusedMatMul;
    output->inputs = fused_inputs;
    output->input_count = fused_input_count;
    output->activation = match.activation_kind;
    output->cast_type = match.cast_type;
    output->bias_source = match.bias_value;
    output->residual_source = match.residual_value;
    output->fused_matmul_source = match.matmul;

    const NodeId stages[] = {match.bias_add, match.activation, match.residual_add, match.cast};
    for (NodeId stage : stages) {
        if (stage != invalid_node && stage != match.output) {
            mark_dead(stage);
        }
    }
    if (match.matmul != match.output) {
        mark_dead(match.matmul);
    }
    return true;
}

}  // namespace graph_matmul_epilogue
