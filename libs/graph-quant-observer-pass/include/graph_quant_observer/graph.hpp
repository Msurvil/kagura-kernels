#pragma once

#include "graph_quant_observer/types.hpp"

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <string>
#include <string_view>
#include <vector>

namespace graph_quant_observer {

enum class OpKind : std::uint8_t {
    Input,
    Constant,
    Conv,
    MatMul,
    Relu,
    Add,
    Mul,
    Activation,
    Observer,
    Quantize,
    Dequantize,
    Output,
    Custom
};

using NodeId = std::uint32_t;

struct Node {
    NodeId id{0};
    OpKind op{OpKind::Custom};
    std::string name;
    std::vector<std::string> inputs;
    std::vector<std::string> outputs;
    ObserverKind observer_kind{ObserverKind::MinMax};
    ObserverConfig observer_config{};
    QuantizationParams quantization{};
    bool scale_folded{false};
};

class Graph {
public:
    Graph() = default;

    NodeId add_node(OpKind op, std::string_view name,
                    std::initializer_list<std::string_view> inputs,
                    std::initializer_list<std::string_view> outputs);
    NodeId add_node(OpKind op, std::string_view name,
                    const std::vector<std::string>& inputs,
                    const std::vector<std::string>& outputs);

    NodeId insert_node_after(NodeId predecessor, Node node);

    [[nodiscard]] const std::vector<Node>& nodes() const noexcept { return nodes_; }
    [[nodiscard]] std::vector<Node>& nodes() noexcept { return nodes_; }
    [[nodiscard]] const Node* find_node(NodeId id) const noexcept;
    [[nodiscard]] Node* find_node(NodeId id) noexcept;
    [[nodiscard]] std::vector<NodeId> consumers_of(std::string_view tensor) const;

private:
    std::vector<Node> nodes_;
    NodeId next_node_id_{1};
};

}  // namespace graph_quant_observer
