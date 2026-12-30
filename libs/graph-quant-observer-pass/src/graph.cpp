#include "graph_quant_observer/graph.hpp"

#include <algorithm>
#include <utility>

namespace graph_quant_observer {

NodeId Graph::add_node(OpKind op, std::string_view name,
                       std::initializer_list<std::string_view> inputs,
                       std::initializer_list<std::string_view> outputs) {
    Node node;
    node.op = op;
    node.name = std::string(name);
    node.inputs.reserve(inputs.size());
    node.outputs.reserve(outputs.size());
    for (const std::string_view input : inputs) {
        node.inputs.emplace_back(input);
    }
    for (const std::string_view output : outputs) {
        node.outputs.emplace_back(output);
    }
    node.id = next_node_id_++;
    nodes_.push_back(std::move(node));
    return nodes_.back().id;
}

NodeId Graph::add_node(OpKind op, std::string_view name,
                       const std::vector<std::string>& inputs,
                       const std::vector<std::string>& outputs) {
    Node node;
    node.op = op;
    node.name = std::string(name);
    node.inputs = inputs;
    node.outputs = outputs;
    node.id = next_node_id_++;
    nodes_.push_back(std::move(node));
    return nodes_.back().id;
}

NodeId Graph::insert_node_after(NodeId predecessor, Node node) {
    const auto found = std::find_if(nodes_.begin(), nodes_.end(),
                                    [predecessor](const Node& candidate) {
                                        return candidate.id == predecessor;
                                    });
    if (found == nodes_.end()) {
        return 0;
    }
    node.id = next_node_id_++;
    const auto insertion = nodes_.insert(found + 1, std::move(node));
    return insertion->id;
}

const Node* Graph::find_node(NodeId id) const noexcept {
    for (const Node& node : nodes_) {
        if (node.id == id) {
            return &node;
        }
    }
    return nullptr;
}

Node* Graph::find_node(NodeId id) noexcept {
    for (Node& node : nodes_) {
        if (node.id == id) {
            return &node;
        }
    }
    return nullptr;
}

std::vector<NodeId> Graph::consumers_of(std::string_view tensor) const {
    std::vector<NodeId> result;
    for (const Node& node : nodes_) {
        if (std::any_of(node.inputs.begin(), node.inputs.end(),
                        [tensor](const std::string& input) { return input == tensor; })) {
            result.push_back(node.id);
        }
    }
    return result;
}

}  // namespace graph_quant_observer
