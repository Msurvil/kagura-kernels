#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace gcfd {

using Id = std::uint32_t;
inline constexpr Id none = (std::numeric_limits<Id>::max)();
inline constexpr std::size_t max_rank = 8;
inline constexpr std::int64_t dynamic_dim = -1;

struct Shape {
    std::size_t rank{};
    std::array<std::int64_t, max_rank> dims{};
};

enum class Op : std::uint8_t {
    input_i64, input_f64, input_tensor,
    const_i64, const_f64, const_shape,
    add, sub, mul, div,
    shape_of, singleton, concat, rank, dim, numel,
    select
};

struct Node {
    Op op;
    std::array<Id, 3> inputs;
    std::int64_t integer{};
    double real{};
    Shape extents{};

    constexpr Node(Op code, Id a = none, Id b = none, Id c = none) noexcept
        : op(code), inputs{a, b, c} {}

    static constexpr Node i64(std::int64_t value) noexcept {
        Node n{Op::const_i64};
        n.integer = value;
        return n;
    }
    static constexpr Node f64(double value) noexcept {
        Node n{Op::const_f64};
        n.real = value;
        return n;
    }
    static constexpr Node tensor(Shape value) noexcept {
        Node n{Op::input_tensor};
        n.extents = value;
        return n;
    }
    static constexpr Node shape(Shape value) noexcept {
        Node n{Op::const_shape};
        n.extents = value;
        return n;
    }
};

struct Graph {
    std::vector<Node> nodes;
    std::vector<Id> outputs;

    Id add(Node node) {
        if (nodes.size() >= none) throw std::length_error("node ID space exhausted");
        nodes.push_back(node);
        return static_cast<Id>(nodes.size() - 1);
    }
};

// A successful optimization shortens nodes to its retained prefix.
struct GraphView {
    std::span<Node> nodes;
    std::span<Id> outputs;
};

enum class Kind : std::uint8_t { integer, real, tensor, shape };

// Supply one entry per original node. Only mapped is part of the result.
struct Scratch {
    Id mapped{none};
    Kind kind{};
    bool live{};
    Shape facts{};
};

enum class Error {
    ok, too_many_nodes, short_workspace, bad_op, bad_edge,
    bad_type, bad_shape, bad_output
};

struct Result {
    Error error{};
    std::size_t index{}; // Offending node or output position on validation failure.
    std::size_t folded{};
    std::size_t bypassed{};
    std::size_t removed{};

    [[nodiscard]] constexpr bool changed() const noexcept {
        return folded != 0 || bypassed != 0 || removed != 0;
    }
};

} // namespace gcfd
