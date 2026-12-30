#include "graph_ssa/graph.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace graph_ssa {
namespace {

Dim width(DType dtype) {
    switch (dtype) {
    case DType::i8: return 1;
    case DType::f16: return 2;
    case DType::i32:
    case DType::f32: return 4;
    case DType::i64:
    case DType::f64: return 8;
    }
    throw std::invalid_argument("invalid dtype");
}

void require(bool condition, const char* message) {
    if (!condition) throw std::invalid_argument(message);
}

TensorType binary_type(Op op, const TensorType& a, const TensorType& b) {
    require(a.dtype() == b.dtype(), "operand dtypes differ");
    const auto x = a.shape();
    const auto y = b.shape();
    if (op == Op::matmul) {
        require(x.size() == 2 && y.size() == 2 && x[1] == y[0],
                "matmul expects [m,k] and [k,n]");
        return {a.dtype(), {x[0], y[1]}};
    }

    std::array<Dim, TensorType::max_rank> dims{};
    const auto rank = std::max(x.size(), y.size());
    for (std::size_t i = 0; i < rank; ++i) {
        const Dim l = i < x.size() ? x[x.size() - 1 - i] : 1;
        const Dim r = i < y.size() ? y[y.size() - 1 - i] : 1;
        require(l == r || l == 1 || r == 1, "incompatible broadcast dimensions");
        dims[rank - 1 - i] = l == 1 ? r : l;
    }
    return {a.dtype(), std::span<const Dim>(dims.data(), rank)};
}

void check_reshape(const TensorType& from, const TensorType& to) {
    require(from.dtype() == to.dtype() && from.elements() == to.elements(),
            "reshape must preserve dtype and element count");
}

const TensorType& lookup(GraphView graph, Value value) {
    if (value.id >= graph.nodes.size()) throw std::out_of_range("undefined SSA value");
    return graph.nodes[value.id].type;
}

} // namespace

TensorType::TensorType(DType dtype, std::span<const Dim> shape) : dtype_(dtype) {
    const Dim element_bytes = width(dtype);
    require(shape.size() <= max_rank, "tensor rank exceeds max_rank");
    rank_ = static_cast<std::uint8_t>(shape.size());
    std::copy(shape.begin(), shape.end(), dims_.begin());

    // A zero anywhere makes the product zero, even after a huge prefix.
    if (std::find(shape.begin(), shape.end(), 0) != shape.end()) {
        elements_ = 0;
        return;
    }
    constexpr Dim limit = std::numeric_limits<Dim>::max();
    for (const Dim d : shape) {
        if (elements_ > limit / d) throw std::overflow_error("element count overflow");
        elements_ *= d;
    }
    if (elements_ > limit / element_bytes) throw std::overflow_error("byte count overflow");
}

Dim TensorType::bytes() const noexcept { return elements_ * width(dtype_); }

void Graph::reserve(std::size_t nodes, std::size_t outputs) {
    nodes_.reserve(nodes);
    outputs_.reserve(outputs);
}

void Graph::clear() noexcept {
    nodes_.clear();
    outputs_.clear();
}

Value Graph::append(Node node) {
    const Value result{nodes_.size()};
    nodes_.push_back(node);
    return result;
}

Value Graph::input(TensorType type) { return append({Op::input, type}); }

Value Graph::relu(Value x) { return append({Op::relu, at(x).type, x}); }

Value Graph::cast(Value x, DType dtype) {
    return append({Op::cast, {dtype, at(x).type.shape()}, x});
}

Value Graph::reshape(Value x, std::span<const Dim> shape) {
    const auto& from = at(x).type;
    const TensorType to{from.dtype(), shape};
    check_reshape(from, to);
    return append({Op::reshape, to, x});
}

Value Graph::add(Value a, Value b) {
    return append({Op::add, binary_type(Op::add, at(a).type, at(b).type), a, b});
}

Value Graph::mul(Value a, Value b) {
    return append({Op::mul, binary_type(Op::mul, at(a).type, at(b).type), a, b});
}

Value Graph::matmul(Value a, Value b) {
    return append({Op::matmul, binary_type(Op::matmul, at(a).type, at(b).type), a, b});
}

void Graph::output(Value x) {
    at(x);
    outputs_.push_back(x);
}

void check_types(GraphView graph) {
    for (const Node& n : graph.nodes) {
        if (n.op == Op::input) {
            require(n.lhs == Value{} && n.rhs == Value{}, "input has operands");
            continue;
        }
        require(n.lhs != Value{}, "missing operand");
        const auto& a = lookup(graph, n.lhs);
        switch (n.op) {
        case Op::add:
        case Op::mul:
        case Op::matmul:
            require(n.rhs != Value{}, "missing second operand");
            require(n.type == binary_type(n.op, a, lookup(graph, n.rhs)), "wrong binary result");
            continue;
        case Op::relu:
            require(n.type == a, "relu must preserve type");
            break;
        case Op::cast:
            require(n.type == TensorType(n.type.dtype(), a.shape()), "cast must preserve shape");
            break;
        case Op::reshape:
            check_reshape(a, n.type);
            break;
        default:
            throw std::invalid_argument("unknown operation");
        }
        require(n.rhs == Value{}, "unexpected second operand");
    }
    for (Value output : graph.outputs) lookup(graph, output);
}

void verify(GraphView graph) {
    check_types(graph);
    for (std::size_t i = 0; i < graph.nodes.size(); ++i) {
        const Node& n = graph.nodes[i];
        require((n.lhs == Value{} || n.lhs.id < i) && (n.rhs == Value{} || n.rhs.id < i),
                "operand must be defined before use");
    }
}

} // namespace graph_ssa
