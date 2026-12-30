#pragma once

#include "gcfd/graph.hpp"
#include "gcfd/detail/evaluate.hpp"
#include "gcfd/detail/validate.hpp"

namespace gcfd {

// The caller owns three disjoint buffers. The prefix view and outputs change in place.
[[nodiscard]] constexpr Result optimize(GraphView& graph, std::span<Scratch> work) noexcept {
    Result result = detail::validate(graph, work);
    if (result.error != Error::ok) return result;

    auto& nodes = graph.nodes;
    for (Id i = 0; i < nodes.size(); ++i) {
        Node& n = nodes[i];
        for (Id& input : n.inputs)
            if (input != none) input = work[input].mapped;

        // Every earlier mapping already points directly at its representative.
        if (n.op == Op::select) {
            const auto [test, yes, no] = n.inputs;
            const Node& cond = nodes[test];
            if (yes == no || cond.op == Op::const_i64) {
                work[i].mapped = (yes == no || cond.integer != 0) ? yes : no;
                ++result.bypassed;
                continue;
            }
        }
        work[i].mapped = i;
        if (detail::fold(n, work[i], graph, work)) ++result.folded;
    }

    for (Id& output : graph.outputs) {
        output = work[output].mapped;
        work[output].live = true;
    }
    for (std::size_t i = nodes.size(); i-- > 0;) {
        if (!work[i].live) continue;
        for (Id input : nodes[i].inputs)
            if (input != none) work[input].live = true;
    }

    // An alias always points backwards, so its final ID is available here too.
    Id kept = 0;
    for (Id i = 0; i < nodes.size(); ++i) {
        auto& slot = work[i];
        if (!slot.live) {
            slot.mapped = slot.mapped == i ? none : work[slot.mapped].mapped;
            continue;
        }
        Node& n = nodes[i];
        for (Id& input : n.inputs)
            if (input != none) input = work[input].mapped;
        if (kept != i) nodes[kept] = n;
        slot.mapped = kept++;
    }
    for (Id& output : graph.outputs) output = work[output].mapped;
    result.removed = nodes.size() - kept;
    nodes = nodes.first(kept);
    return result;
}

// Validate before mutation, fold forward, then compact in original order.
// On success scratch[i].mapped is the new representative of i, or none.
[[nodiscard]] Result optimize(Graph& graph, std::span<Scratch> scratch) noexcept;

} // namespace gcfd
