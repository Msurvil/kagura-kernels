#include <gsi/graph.hpp>

#include <algorithm>
#include <numeric>
#include <stdexcept>

namespace gsi {

std::span<const Arc> Graph::Adjacency::at(NodeId id) const {
    if (offsets.empty() || id >= offsets.size() - 1) {
        throw std::out_of_range("invalid node ID");
    }
    return std::span<const Arc>(arcs).subspan(offsets[id], offsets[id + 1] - offsets[id]);
}

Graph::Graph(std::span<const Node> nodes, std::span<const Edge> edges) {
    if (nodes.size() >= UINT32_MAX) {
        throw std::length_error("too many nodes");
    }
    nodes_.assign(nodes.begin(), nodes.end());
    inputs_.offsets.resize(size() + 1);
    outputs_.offsets.resize(size() + 1);
    for (const auto& edge : edges) {
        if (edge.from >= size() || edge.to >= size()) {
            throw std::out_of_range("invalid edge endpoint");
        }
        ++inputs_.offsets[edge.to + 1];
        ++outputs_.offsets[edge.from + 1];
    }

    auto build = [&](Adjacency& index, bool incoming) {
        auto& offsets = index.offsets;
        std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
        auto cursor = offsets;
        index.arcs.resize(edges.size());
        for (const auto& edge : edges) {
            const auto src = incoming ? edge.to : edge.from;
            const auto dst = incoming ? edge.from : edge.to;
            index.arcs[cursor[src]++] = {dst, edge.port};
        }
        for (NodeId id = 0; id < size(); ++id) {
            std::ranges::sort(std::span<Arc>(index.arcs).subspan(
                offsets[id], offsets[id + 1] - offsets[id]));
        }
    };
    build(inputs_, true);
    build(outputs_, false);

    by_type_.resize(size());
    std::iota(by_type_.begin(), by_type_.end(), NodeId{0});
    std::ranges::sort(by_type_, [&](NodeId a, NodeId b) {
        return nodes_[a] == nodes_[b] ? a < b : nodes_[a] < nodes_[b];
    });
    has_wildcards_ = std::ranges::any_of(nodes_, [](Node n) {
        return n.op == any_type || n.dtype == any_type;
    });
}

std::span<const NodeId> Graph::candidates(Node type) const {
    // A dtype alone is not a prefix of the (op, dtype, ID) index.
    if (type.op == any_type) {
        return by_type_;
    }
    auto key = [&](NodeId id) {
        const auto n = nodes_[id];
        return Node{n.op, type.dtype == any_type ? any_type : n.dtype};
    };
    const auto range = std::ranges::equal_range(by_type_, type, {}, key);
    return {range.begin(), range.end()};
}

} // namespace gsi
