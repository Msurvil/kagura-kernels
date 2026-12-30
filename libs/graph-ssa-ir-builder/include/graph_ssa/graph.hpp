#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <span>
#include <string>
#include <vector>

namespace graph_ssa {

using Dim = std::uint64_t;
enum class DType : std::uint8_t { i8, i32, i64, f16, f32, f64 };

class TensorType {
public:
    static constexpr std::size_t max_rank = 8;

    TensorType(DType dtype, std::span<const Dim> shape);
    TensorType(DType dtype, std::initializer_list<Dim> shape = {})
        : TensorType(dtype, std::span<const Dim>(shape)) {}

    DType dtype() const noexcept { return dtype_; }
    std::span<const Dim> shape() const noexcept { return {dims_.data(), rank_}; }
    Dim elements() const noexcept { return elements_; }
    Dim bytes() const noexcept;
    bool operator==(const TensorType&) const = default;

private:
    std::array<Dim, max_rank> dims_{};
    Dim elements_ = 1;
    DType dtype_;
    std::uint8_t rank_;
};

enum class Op : std::uint8_t { input, relu, cast, reshape, add, mul, matmul };

// Each node defines one value. Value{} denotes an absent operand.
struct Value {
    std::size_t id = static_cast<std::size_t>(-1);
    bool operator==(const Value&) const = default;
};

struct Node {
    Op op;
    TensorType type;
    Value lhs{}, rhs{};
};

struct GraphView {
    std::span<const Node> nodes;
    std::span<const Value> outputs{};
};

class Graph {
public:
    void reserve(std::size_t nodes, std::size_t outputs = 0);
    void clear() noexcept;
    GraphView view() const noexcept { return {nodes_, outputs_}; }
    const Node& at(Value v) const { return nodes_.at(v.id); }

    Value input(TensorType type);
    Value relu(Value x);
    Value cast(Value x, DType dtype);
    Value reshape(Value x, std::span<const Dim> shape);
    Value reshape(Value x, std::initializer_list<Dim> shape) {
        return reshape(x, std::span<const Dim>(shape));
    }
    Value add(Value a, Value b);
    Value mul(Value a, Value b);
    Value matmul(Value a, Value b);
    void output(Value x);

private:
    Value append(Node node);
    std::vector<Node> nodes_;
    std::vector<Value> outputs_;
};

// Check signatures, references and outputs, allowing forward references.
void check_types(GraphView graph);
// Also require each operand to precede its user in storage order.
void verify(GraphView graph);

class Workspace {
public:
    void reserve(std::size_t nodes);
    // Valid until the workspace is reused. Traverses disconnected nodes too.
    std::span<const Value> topological_sort(GraphView graph);
    void serialize(GraphView graph, std::string& destination);

private:
    enum class State : std::uint8_t { unseen, active, done };
    void visit(GraphView graph, Value root);

    std::vector<State> state_;
    std::vector<Value> stack_, order_;
    std::vector<std::size_t> number_;
};

std::string serialize(GraphView graph);

} // namespace graph_ssa
