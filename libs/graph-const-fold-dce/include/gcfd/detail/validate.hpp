#pragma once

#include "gcfd/graph.hpp"

namespace gcfd::detail {

constexpr Error infer(const Node& n, std::size_t i, std::span<Scratch> work) noexcept {
    auto& out = work[i];
    out = {};
    const auto [a, b, c] = n.inputs;
    const auto edges = [&](std::size_t count) {
        for (std::size_t k = 0; k < n.inputs.size(); ++k) {
            if (k < count ? n.inputs[k] >= i : n.inputs[k] != none) return false;
        }
        return true;
    };
    switch (n.op) {
    case Op::input_i64: case Op::const_i64:
    case Op::input_f64: case Op::const_f64:
        if (!edges(0)) return Error::bad_edge;
        out.kind = n.op == Op::input_i64 || n.op == Op::const_i64 ? Kind::integer : Kind::real;
        break;
    case Op::input_tensor: case Op::const_shape:
        if (!edges(0)) return Error::bad_edge;
        if (n.extents.rank > max_rank) return Error::bad_shape;
        for (std::size_t j = 0; j < n.extents.rank; ++j) {
            if (n.extents.dims[j] < (n.op == Op::input_tensor ? dynamic_dim : 0))
                return Error::bad_shape;
        }
        out.kind = n.op == Op::input_tensor ? Kind::tensor : Kind::shape;
        out.facts = n.extents;
        break;
    case Op::add: case Op::sub: case Op::mul: case Op::div:
        if (!edges(2)) return Error::bad_edge;
        out.kind = work[a].kind;
        if (out.kind != work[b].kind || (out.kind != Kind::integer && out.kind != Kind::real))
            return Error::bad_type;
        break;
    case Op::shape_of: case Op::singleton:
        if (!edges(1)) return Error::bad_edge;
        if (work[a].kind != (n.op == Op::shape_of ? Kind::tensor : Kind::integer))
            return Error::bad_type;
        out.kind = Kind::shape;
        out.facts.rank = n.op == Op::shape_of ? work[a].facts.rank : 1;
        break;
    case Op::concat:
        if (!edges(2)) return Error::bad_edge;
        if (work[a].kind != Kind::shape || work[b].kind != Kind::shape) return Error::bad_type;
        out.kind = Kind::shape;
        out.facts.rank = work[a].facts.rank + work[b].facts.rank;
        if (out.facts.rank > max_rank) return Error::bad_shape;
        break;
    case Op::rank: case Op::numel: case Op::dim:
        if (!edges(n.op == Op::dim ? 2 : 1)) return Error::bad_edge;
        if (work[a].kind != Kind::shape || (n.op == Op::dim && work[b].kind != Kind::integer))
            return Error::bad_type;
        out.kind = Kind::integer;
        break;
    case Op::select:
        if (!edges(3)) return Error::bad_edge;
        if (work[a].kind != Kind::integer || work[b].kind != work[c].kind)
            return Error::bad_type;
        if (work[b].facts.rank != work[c].facts.rank) return Error::bad_shape;
        out.kind = work[b].kind;
        out.facts.rank = work[b].facts.rank;
        break;
    default:
        return Error::bad_op;
    }
    return Error::ok;
}

constexpr Result validate(const GraphView& g, std::span<Scratch> work) noexcept {
    if (g.nodes.size() > none) return {Error::too_many_nodes};
    if (work.size() < g.nodes.size()) return {Error::short_workspace};
    for (std::size_t i = 0; i < g.nodes.size(); ++i) {
        const Error error = infer(g.nodes[i], i, work);
        if (error != Error::ok) return {error, i};
    }
    for (std::size_t i = 0; i < g.outputs.size(); ++i) {
        if (g.outputs[i] >= g.nodes.size()) return {Error::bad_output, i};
    }
    return {};
}

} // namespace gcfd::detail
