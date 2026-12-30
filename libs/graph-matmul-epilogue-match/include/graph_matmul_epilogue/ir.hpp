#pragma once

#include "graph_matmul_epilogue/types.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace graph_matmul_epilogue {

class Graph {
public:
    Graph() = default;
    explicit Graph(std::size_t expected_nodes);

    void reserve(std::size_t expected_nodes);

    [[nodiscard]] NodeId add_input();
    [[nodiscard]] NodeId add_matmul(NodeId lhs, NodeId rhs);
    [[nodiscard]] NodeId add_bias_add(NodeId value, NodeId bias);
    [[nodiscard]] NodeId add_activation(NodeId value, ActivationKind kind);
    [[nodiscard]] NodeId add_residual_add(NodeId value, NodeId residual);
    [[nodiscard]] NodeId add_cast(NodeId value, DataType type);

    [[nodiscard]] std::size_t size() const noexcept;
    [[nodiscard]] bool contains(NodeId id) const noexcept;
    [[nodiscard]] const Node* find(NodeId id) const noexcept;
    [[nodiscard]] Node* find_mutable(NodeId id) noexcept;
    [[nodiscard]] std::uint32_t use_count(NodeId id) const noexcept;

    // Applies a previously validated match while preserving the output node ID.
    [[nodiscard]] bool replace_with_fused(const Match& match) noexcept;

private:
    [[nodiscard]] NodeId append_node(OpCode opcode, const std::array<NodeId, 4>& inputs,
                                     std::uint8_t input_count) ;
    [[nodiscard]] bool inputs_are_valid(const std::array<NodeId, 4>& inputs,
                                        std::uint8_t input_count) const noexcept;
    void mark_dead(NodeId id) noexcept;

    std::vector<Node> nodes_;
    std::vector<std::uint32_t> use_counts_;
};

}  // namespace graph_matmul_epilogue
