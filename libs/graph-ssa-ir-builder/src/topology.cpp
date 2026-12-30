#include "graph_ssa/graph.hpp"

#include <charconv>
#include <stdexcept>

namespace graph_ssa {

void Workspace::reserve(std::size_t nodes) {
    state_.reserve(nodes);
    stack_.reserve(nodes);
    order_.reserve(nodes);
    number_.reserve(nodes);
}

void Workspace::visit(GraphView graph, Value root) {
    const auto enter = [this](Value v) {
        if (v == Value{} || state_[v.id] == State::done) return false;
        if (state_[v.id] == State::active) throw std::invalid_argument("cycle in graph");
        stack_.push_back(v);
        state_[v.id] = State::active;
        return true;
    };

    enter(root);
    while (!stack_.empty()) {
        const Value v = stack_.back();
        const auto& node = graph.nodes[v.id];
        // Rechecking at most two children avoids a recursion limit or a frame cursor.
        if (enter(node.lhs) || enter(node.rhs)) continue;
        state_[v.id] = State::done;
        order_.push_back(v);
        stack_.pop_back();
    }
}

std::span<const Value> Workspace::topological_sort(GraphView graph) {
    check_types(graph);
    stack_.clear();
    order_.clear();
    state_.assign(graph.nodes.size(), State::unseen);

    // Input slots form the positional interface. Schedule shared expressions once.
    for (std::size_t i = 0; i < graph.nodes.size(); ++i) {
        if (graph.nodes[i].op == Op::input) visit(graph, Value{i});
    }
    for (Value output : graph.outputs) visit(graph, output);
    for (std::size_t i = 0; i < graph.nodes.size(); ++i) visit(graph, Value{i});
    return order_;
}

namespace {

void decimal(std::string& text, std::uint64_t value) {
    char buffer[20];
    const auto result = std::to_chars(buffer, buffer + sizeof(buffer), value);
    text.append(buffer, static_cast<std::size_t>(result.ptr - buffer));
}

} // namespace

void Workspace::serialize(GraphView graph, std::string& destination) {
    constexpr const char* ops[] = {"input", "relu", "cast", "reshape", "add", "mul", "matmul"};
    constexpr const char* types[] = {"i8", "i32", "i64", "f16", "f32", "f64"};
    const auto order = topological_sort(graph);
    number_.resize(order.size());
    const auto reference = [&](Value v) {
        destination += '%';
        decimal(destination, number_[v.id]);
    };

    destination = "graph-ssa 1\n";
    for (std::size_t i = 0; i < order.size(); ++i) {
        const auto v = order[i];
        number_[v.id] = i;
        const Node& node = graph.nodes[v.id];
        reference(v);
        destination += " = ";
        destination += ops[static_cast<std::size_t>(node.op)];
        destination += '(';
        if (node.lhs != Value{}) reference(node.lhs);
        if (node.rhs != Value{}) {
            destination += ',';
            reference(node.rhs);
        }
        destination += ") : ";
        destination += types[static_cast<std::size_t>(node.type.dtype())];
        destination += '[';
        const auto shape = node.type.shape();
        for (std::size_t d = 0; d < shape.size(); ++d) {
            if (d != 0) destination += ',';
            decimal(destination, shape[d]);
        }
        destination += "]\n";
    }
    destination += "return(";
    for (std::size_t i = 0; i < graph.outputs.size(); ++i) {
        if (i != 0) destination += ',';
        reference(graph.outputs[i]);
    }
    destination += ")\n";
}

std::string serialize(GraphView graph) {
    Workspace workspace;
    std::string text;
    workspace.serialize(graph, text);
    return text;
}

} // namespace graph_ssa
