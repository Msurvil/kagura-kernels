#pragma once

#include "gcfd/graph.hpp"

#include <bit>
#include <optional>

namespace gcfd::detail {

using Int = std::int64_t;
using MaybeInt = std::optional<Int>;

constexpr MaybeInt integer(Op op, Int a, Int b) noexcept {
    constexpr auto lo = (std::numeric_limits<Int>::min)();
    constexpr auto hi = (std::numeric_limits<Int>::max)();
    switch (op) {
    case Op::add:
        if ((b > 0 && a > hi - b) || (b < 0 && a < lo - b)) return {};
        return a + b;
    case Op::sub:
        if ((b > 0 && a < lo + b) || (b < 0 && a > hi + b)) return {};
        return a - b;
    case Op::mul:
        if (a > 0 && (b < lo / a || b > hi / a)) return {};
        if (a < 0 && ((b > 0 && a < lo / b) || (b < 0 && a < hi / b))) return {};
        return a * b;
    case Op::div:
        if (b == 0 || (a == lo && b == -1)) return {};
        return a / b;
    default:
        return {};
    }
}

constexpr bool finite(double value) noexcept {
    static_assert(std::numeric_limits<double>::is_iec559 && sizeof(double) == 8);
    constexpr auto exponent = UINT64_C(0x7ff0000000000000);
    return (std::bit_cast<std::uint64_t>(value) & exponent) != exponent;
}

constexpr std::optional<double> real(Op op, double a, double b) noexcept {
    if (!finite(a) || !finite(b)) return {};
    double value{};
    switch (op) {
    case Op::add: value = a + b; break;
    case Op::sub: value = a - b; break;
    case Op::mul: value = a * b; break;
    case Op::div:
        if (b == 0.0) return {};
        value = a / b;
        break;
    default: return {};
    }
    if (!finite(value)) return {};
    return value;
}

constexpr MaybeInt query(Op op, const Shape& s, const Node* axis) noexcept {
    const auto rank = static_cast<Int>(s.rank);
    if (op == Op::rank) return rank;
    if (op == Op::dim) {
        if (axis->op != Op::const_i64) return {};
        Int k = axis->integer;
        if (k < 0) k += rank;
        if (k < 0 || k >= rank) return {};
        const auto extent = s.dims[static_cast<std::size_t>(k)];
        if (extent == dynamic_dim) return {};
        return extent;
    }
    // A zero extent determines the product even after an unknown or huge prefix.
    for (std::size_t k = 0; k < s.rank; ++k)
        if (s.dims[k] == 0) return 0;
    MaybeInt product{1};
    for (std::size_t k = 0; k < s.rank; ++k) {
        if (s.dims[k] == dynamic_dim) return {};
        product = integer(Op::mul, *product, s.dims[k]);
        if (!product) return {};
    }
    return product;
}

// Forward shape facts survive even when the complete vector cannot be materialized.
constexpr bool fold(Node& n, Scratch& out, const GraphView& g, std::span<const Scratch> work) noexcept {
    const auto [a, b, c] = n.inputs;
    Shape& s = out.facts;
    switch (n.op) {
    case Op::add: case Op::sub: case Op::mul: case Op::div: {
        const Node& x = g.nodes[a];
        const Node& y = g.nodes[b];
        if (x.op == Op::const_i64 && y.op == Op::const_i64) {
            const auto result = integer(n.op, x.integer, y.integer);
            if (!result) return false;
            n = Node::i64(*result);
        } else if (x.op == Op::const_f64 && y.op == Op::const_f64) {
            const auto result = real(n.op, x.real, y.real);
            if (!result) return false;
            n = Node::f64(*result);
        } else {
            return false;
        }
        return true;
    }
    case Op::rank: case Op::numel: case Op::dim: {
        const auto value = query(n.op, work[a].facts, b == none ? nullptr : &g.nodes[b]);
        if (!value) return false;
        n = Node::i64(*value);
        return true;
    }
    case Op::shape_of:
        s = work[a].facts;
        break;
    case Op::singleton:
        s.dims[0] = g.nodes[a].op == Op::const_i64 && g.nodes[a].integer >= 0
            ? g.nodes[a].integer : dynamic_dim;
        break;
    case Op::concat:
        for (std::size_t k = 0; k < s.rank; ++k) {
            const auto split = work[a].facts.rank;
            s.dims[k] = k < split ? work[a].facts.dims[k] : work[b].facts.dims[k - split];
        }
        break;
    case Op::select:
        for (std::size_t k = 0; k < s.rank; ++k) {
            const auto left = work[b].facts.dims[k];
            s.dims[k] = left == work[c].facts.dims[k] ? left : dynamic_dim;
        }
        if (out.kind != Kind::shape) return false;
        break;
    default:
        return false;
    }
    for (std::size_t k = 0; k < s.rank; ++k)
        if (s.dims[k] == dynamic_dim) return false;
    n = Node::shape(s);
    return true;
}

} // namespace gcfd::detail
