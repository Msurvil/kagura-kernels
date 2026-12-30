#include "gpcut/partition.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace gpcut {
namespace {

constexpr Index none = (std::numeric_limits<Index>::max)();
constexpr Cost limit = (std::numeric_limits<Cost>::max)();

Index vertex_count(Index nodes) {
    if (nodes > none - 2) {
        throw std::length_error("too many vertices");
    }
    return nodes + 2;
}

Index arc_count(Index nodes, Index edges) {
    // One terminal link per variable and up to two directed links per edge.
    // Every link owns its reverse so even a full-width capacity is safe.
    if (nodes > none / 2 || edges > (none - nodes * 2) / 4) {
        throw std::length_error("too many arcs");
    }
    return nodes * 2 + edges * 4;
}

Index pin(Graph graph, Index v) noexcept {
    return graph.pins.empty() ? unpinned : graph.pins[v];
}

bool add_cost(Cost& sum, Cost term) noexcept {
    if (term > limit - sum) {
        return false;
    }
    sum += term;
    return true;
}

} // namespace

Workspace::Workspace(Index max_nodes, Index max_edges)
    : vertices_(vertex_count(max_nodes)), arcs_(arc_count(max_nodes, max_edges)),
      scratch_(vertices_.size()), max_edges_(max_edges) {}

void Workspace::reset(Index count) noexcept {
    used_ = 0;
    for (Index i = 0; i < count; ++i) {
        vertices_[i].first = none;
    }
}

void Workspace::connect(Index from, Index to, Cost capacity) noexcept {
    arcs_[used_] = {to, vertices_[from].first, capacity};
    vertices_[from].first = used_++;
    arcs_[used_] = {from, vertices_[to].first, 0};
    vertices_[to].first = used_++;
}

bool Workspace::acyclic(Index nodes, std::span<const Edge> edges) noexcept {
    // Reuse the flow adjacency and BFS queue for a topological traversal.
    reset(nodes);
    for (Index v = 0; v < nodes; ++v) {
        vertices_[v].level = 0;
    }
    for (const Edge& edge : edges) {
        connect(edge.from, edge.to, 1);
        ++vertices_[edge.to].level;
    }
    Index end = 0;
    for (Index v = 0; v < nodes; ++v) {
        if (vertices_[v].level == 0) {
            scratch_[end++] = v;
        }
    }
    for (Index i = 0; i < end; ++i) {
        const Index v = scratch_[i];
        for (Index a = vertices_[v].first; a != none; a = arcs_[a].next) {
            const Arc& arc = arcs_[a];
            if (arc.capacity && --vertices_[arc.to].level == 0) {
                scratch_[end++] = arc.to;
            }
        }
    }
    return end == nodes;
}

bool Workspace::layers(Index source, Index sink) noexcept {
    for (Index v = 0; v <= sink; ++v) {
        vertices_[v].level = none;
        vertices_[v].current = vertices_[v].first;
    }
    vertices_[source].level = 0;
    scratch_[0] = source;
    Index end = 1;
    for (Index i = 0; i < end; ++i) {
        const Vertex& v = vertices_[scratch_[i]];
        for (Index a = v.first; a != none; a = arcs_[a].next) {
            const Arc& arc = arcs_[a];
            Vertex& next = vertices_[arc.to];
            if (arc.capacity && next.level == none) {
                next.level = v.level + 1;
                // All vertices closer than the sink already have levels.
                // A failed search still visits the entire source shore.
                if (arc.to == sink) {
                    return true;
                }
                scratch_[end++] = arc.to;
            }
        }
    }
    return false;
}

void Workspace::blocking_flow(Index source, Index sink) noexcept {
    // Iterative depth-first search. The queue now holds a path of arc indices.
    Index depth = 0;
    Index v = source;
    for (;;) {
        if (v == sink) {
            Cost amount = limit;
            for (Index i = 0; i < depth; ++i) {
                amount = (std::min)(amount, arcs_[scratch_[i]].capacity);
            }
            for (Index i = 0; i < depth; ++i) {
                const Index a = scratch_[i];
                arcs_[a].capacity -= amount;
                arcs_[a ^ 1].capacity += amount;
            }
            depth = 0;
            v = source;
            continue;
        }

        Index& a = vertices_[v].current;
        while (a != none) {
            const Arc& arc = arcs_[a];
            if (arc.capacity && vertices_[arc.to].level == vertices_[v].level + 1) {
                break;
            }
            a = arc.next;
        }
        if (a != none) {
            scratch_[depth++] = a;
            v = arcs_[a].to;
        } else if (v == source) {
            return;
        } else {
            vertices_[v].level = none;
            const Index parent = scratch_[--depth];
            v = arcs_[parent ^ 1].to;
            vertices_[v].current = arcs_[parent].next;
        }
    }
}

bool Workspace::expand(Graph graph, Index nodes, Index target) noexcept {
    const Index source = nodes;
    const Index sink = nodes + 1;
    reset(nodes + 2);

    // Source side switches to target. Fixed vertices are folded into their
    // neighbors' terminal costs, so pins never require an infinite capacity.
    const auto active = [&](Index v) {
        return vertices_[v].device != target && pin(graph, v) == unpinned;
    };
    for (Index v = 0; v < nodes; ++v) {
        if (!active(v)) {
            continue;
        }
        const Index row = v * graph.devices;
        const Cost keep = graph.compute[row + vertices_[v].device];
        const Cost change = graph.compute[row + target];
        if (keep > change) {
            connect(source, v, keep - change);
        } else if (change > keep) {
            connect(v, sink, change - keep);
        }
    }

    for (const Edge& edge : graph.edges) {
        const Cost weight = edge.bytes * graph.cost_per_byte;
        Index u = edge.from;
        Index v = edge.to;
        if (!weight || (!active(u) && !active(v))) {
            continue;
        }
        if (!active(u)) {
            std::swap(u, v);
        }
        const bool same = vertices_[u].device == vertices_[v].device;
        if (!active(v)) {
            if (same) {
                connect(u, sink, weight);
            } else if (vertices_[v].device == target) {
                connect(source, u, weight);
            }
        } else if (same) {
            connect(u, v, weight);
            connect(v, u, weight);
        } else {
            // Distinct current devices: pay once if u stays, or if u
            // switches but v stays. Switching both costs zero.
            connect(source, u, weight);
            connect(u, v, weight);
        }
    }

    while (layers(source, sink)) {
        blocking_flow(source, sink);
    }
    // The reachable shore is contained in every minimum source shore.
    // If keeping everyone was optimal this shore contains no variables.
    bool changed = false;
    for (Index v = 0; v < nodes; ++v) {
        if (vertices_[v].level != none) {
            vertices_[v].device = target;
            changed = true;
        }
    }
    return changed;
}

Result Workspace::measure(Graph graph, Index nodes) const noexcept {
    Result result{Status::ok};
    for (Index v = 0; v < nodes; ++v) {
        const Cost cost = graph.compute[v * graph.devices + vertices_[v].device];
        if (!add_cost(result.compute_cost, cost)) {
            return {Status::overflow};
        }
    }
    for (const Edge& edge : graph.edges) {
        if (vertices_[edge.from].device != vertices_[edge.to].device) {
            ++result.cut_edges;
            if (!add_cost(result.transfer_bytes, edge.bytes)) {
                return {Status::overflow};
            }
        }
    }
    if (graph.cost_per_byte && result.transfer_bytes > limit / graph.cost_per_byte) {
        return {Status::overflow};
    }
    result.transfer_cost = result.transfer_bytes * graph.cost_per_byte;
    result.total_cost = result.compute_cost;
    if (!add_cost(result.total_cost, result.transfer_cost)) {
        return {Status::overflow};
    }
    return result;
}

Result Workspace::partition(Graph graph, std::span<Index> placement,
                            std::span<Cost> device_compute) noexcept {
    const Index count = graph.devices;
    if (!count || graph.compute.size() % count != 0) {
        return {Status::invalid_shape};
    }
    const Index nodes = graph.compute.size() / count;
    if (placement.size() != nodes || device_compute.size() != count ||
        (!graph.pins.empty() && graph.pins.size() != nodes)) {
        return {Status::invalid_shape};
    }
    if (vertices_.size() < 2 || nodes > vertices_.size() - 2 ||
        graph.edges.size() > max_edges_) {
        return {Status::insufficient_workspace};
    }
    for (Index v = 0; v < nodes; ++v) {
        const Index fixed = pin(graph, v);
        if (fixed != unpinned && fixed >= count) {
            return {Status::invalid_device};
        }
        Index device = fixed;
        if (device == unpinned) {
            device = 0;
            if (count > 2) {
                const Index row = v * count;
                for (Index d = 1; d < count; ++d) {
                    if (graph.compute[row + d] < graph.compute[row + device]) {
                        device = d;
                    }
                }
            }
        }
        vertices_[v].device = device;
    }
    for (const Edge& edge : graph.edges) {
        if (edge.from >= nodes || edge.to >= nodes) {
            return {Status::invalid_edge};
        }
        if (graph.cost_per_byte && edge.bytes > limit / graph.cost_per_byte) {
            return {Status::overflow};
        }
    }
    if (!acyclic(nodes, graph.edges)) {
        return {Status::cycle};
    }

    if (count == 2) {
        expand(graph, nodes, 1);
    } else if (count > 2 && nodes) {
        bool changed;
        do {
            changed = false;
            for (Index target = 0; target < count; ++target) {
                if (expand(graph, nodes, target)) {
                    changed = true;
                }
            }
        } while (changed);
    }

    const Result result = measure(graph, nodes);
    if (result) {
        std::fill(device_compute.begin(), device_compute.end(), Cost{0});
        for (Index v = 0; v < nodes; ++v) {
            const Index d = vertices_[v].device;
            placement[v] = d;
            device_compute[d] += graph.compute[v * count + d];
        }
    }
    return result;
}

} // namespace gpcut
