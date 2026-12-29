#include "graph_fuser/topology.hpp"

#include <algorithm>
#include <array>
#include <functional>
#include <optional>
#include <queue>
#include <stdexcept>
#include <tuple>

namespace graph_fuser {
namespace {

using Slot = BufferSlot;
using Edges = std::vector<Dependency>;

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::invalid_argument(message);
    }
}

bool edge_less(const Dependency& a, const Dependency& b) {
    return std::tie(a.from, a.to, a.hazard, a.slot) < std::tie(b.from, b.to, b.hazard, b.slot);
}

struct Access {
    Slot source;
    Slot destination;
    bool uses_parameters;
};

Access access(const Node& node) {
    if (const auto* kernel = std::get_if<KernelNode>(&node)) {
        if (kernel->kernel == Kernel::Post) {
            require(kernel->layer < layer_count, "invalid post layer");
            return {Slot::State, Slot::Outbound, true};
        }
        require(kernel->kernel == Kernel::Pre && kernel->layer > 0 && kernel->layer <= layer_count,
                "invalid pre kernel");
        return {Slot::Inbound, Slot::State, true};
    }
    if (std::holds_alternative<MemcpyD2H>(node)) {
        return {Slot::Outbound, Slot::Staging, false};
    }
    if (std::holds_alternative<MemcpyH2D>(node)) {
        return {Slot::Staging, Slot::Inbound, false};
    }
    require(std::get<HostBarrier>(node).layer < layer_count, "invalid routing layer");
    return {Slot::Staging, Slot::Staging, true};
}

StepKind classify(const Node& node, Mode mode) {
    if (std::holds_alternative<HostBarrier>(node)) {
        return StepKind::Host;
    }
    if (mode == Mode::Split && !std::holds_alternative<KernelNode>(node)) {
        return StepKind::EagerCopy;
    }
    return StepKind::Graph;
}

Plan schedule(const Dag& dag, Mode mode) {
    Plan plan{mode, {}, {}};
    std::vector<Location> locations(dag.nodes.size());
    for (const auto id : topological_order(dag)) {
        const auto kind = classify(dag.nodes[id], mode);
        if (mode == Mode::Split || kind != StepKind::Graph || plan.steps.empty() ||
            plan.steps.back().kind != StepKind::Graph) {
            plan.steps.push_back({kind, {}});
        }
        auto& nodes = plan.steps.back().nodes;
        locations[id] = {plan.steps.size() - 1, nodes.size()};
        nodes.push_back(id);
    }
    plan.edges.reserve(dag.edges.size());
    for (const auto& edge : dag.edges) {
        plan.edges.push_back({locations[edge.from], locations[edge.to], edge.hazard, edge.slot});
    }
    return plan;
}

} // namespace

std::vector<Dependency> infer_dependencies(std::span<const Node> nodes) {
    struct History {
        std::optional<NodeId> writer;
        std::vector<NodeId> readers;
    };
    std::array<History, static_cast<std::size_t>(Slot::None)> history{};
    Edges edges;
    std::optional<NodeId> fence;
    for (NodeId id = 0; id < nodes.size(); ++id) {
        const auto op = access(nodes[id]);
        const auto read = [&](Slot slot) {
            auto& last = history[static_cast<std::size_t>(slot)];
            if (last.writer) {
                edges.push_back({*last.writer, id, Hazard::RAW, slot});
            } else {
                require(slot == Slot::State || slot == Slot::Parameters, "uninitialized buffer read");
            }
            last.readers.push_back(id);
        };
        read(op.source);
        if (op.uses_parameters) {
            read(Slot::Parameters);
        }

        auto& last = history[static_cast<std::size_t>(op.destination)];
        if (last.writer) {
            edges.push_back({*last.writer, id, Hazard::WAW, op.destination});
        }
        // A read-modify-write does not depend on itself.
        for (const auto reader : last.readers) {
            if (reader != id) {
                edges.push_back({reader, id, Hazard::WAR, op.destination});
            }
        }
        last.readers.clear();
        last.writer = id;

        // Fence independent branches as well as the actual staging data flow.
        if (fence) {
            edges.push_back({*fence, id, Hazard::Control, Slot::None});
        }
        if (std::holds_alternative<HostBarrier>(nodes[id])) {
            for (NodeId i = fence ? *fence + 1 : 0; i < id; ++i) {
                edges.push_back({i, id, Hazard::Control, Slot::None});
            }
            fence = id;
        }
    }
    return edges;
}

Dag make_decode_dag(std::size_t route_every) {
    Dag dag;
    for (std::size_t l = 0; l < layer_count; ++l) {
        dag.nodes.emplace_back(KernelNode{Kernel::Post, l});
        dag.nodes.emplace_back(MemcpyD2H{});
        if (route_every && (l + 1) % route_every == 0) {
            dag.nodes.emplace_back(HostBarrier{l});
        }
        dag.nodes.emplace_back(MemcpyH2D{});
        dag.nodes.emplace_back(KernelNode{Kernel::Pre, l + 1});
    }
    dag.edges = infer_dependencies(dag.nodes);
    return dag;
}

std::vector<NodeId> topological_order(const Dag& dag) {
    const auto size = dag.nodes.size();
    require(size != 0, "empty DAG");
    std::vector<std::vector<NodeId>> successors(size);
    std::vector<std::size_t> indegree(size);
    for (const auto& edge : dag.edges) {
        require(edge.from < size && edge.to < size, "edge out of range");
        successors[edge.from].push_back(edge.to);
        ++indegree[edge.to];
    }
    std::priority_queue<NodeId, std::vector<NodeId>, std::greater<>> ready;
    for (NodeId i = 0; i < size; ++i) {
        if (!indegree[i]) {
            ready.push(i);
        }
    }
    std::vector<NodeId> order;
    while (!ready.empty()) {
        const auto id = ready.top();
        ready.pop();
        order.push_back(id);
        for (const auto next : successors[id]) {
            if (--indegree[next] == 0) {
                ready.push(next);
            }
        }
    }
    require(order.size() == size, "cycle in decode DAG");

    auto required = infer_dependencies(dag.nodes);
    auto given = dag.edges;
    std::sort(required.begin(), required.end(), edge_less);
    std::sort(given.begin(), given.end(), edge_less);
    require(std::adjacent_find(given.begin(), given.end()) == given.end(), "duplicate edge");
    require(std::includes(given.begin(), given.end(), required.begin(), required.end(), edge_less),
            "missing hazard or host fence");
    for (const auto& edge : given) {
        if (edge.hazard == Hazard::Control) {
            require(edge.slot == Slot::None, "control edge has a buffer");
        } else {
            require(std::binary_search(required.begin(), required.end(), edge, edge_less),
                    "spurious buffer dependency");
        }
    }
    return order;
}

void validate_dag(const Dag& dag) {
    (void)topological_order(dag);
}

Plan split_graph_islands(const Dag& dag) {
    return schedule(dag, Mode::Split);
}

Plan fuse_graph_islands(const Dag& dag) {
    return schedule(dag, Mode::Fused);
}

void validate_plan(const Dag& dag, const Plan& plan) {
    validate_dag(dag);
    require(plan.mode == Mode::Split || plan.mode == Mode::Fused, "invalid replay mode");
    std::vector<bool> seen(dag.nodes.size());
    bool previous_graph = false;
    for (const auto& step : plan.steps) {
        require(!step.nodes.empty(), "empty step");
        if (plan.mode == Mode::Fused && step.kind == StepKind::Graph) {
            require(!previous_graph, "nonmaximal graph island");
        } else {
            require(step.nodes.size() == 1, "expected a single operation");
        }
        previous_graph = step.kind == StepKind::Graph;
        for (const auto id : step.nodes) {
            require(id < seen.size() && !seen[id], "invalid or duplicate node");
            require(classify(dag.nodes[id], plan.mode) == step.kind, "node in wrong step");
            seen[id] = true;
        }
    }
    require(std::find(seen.begin(), seen.end(), false) == seen.end(), "missing node");

    auto original = [&](Location loc) {
        require(loc.step < plan.steps.size() && loc.offset < plan.steps[loc.step].nodes.size(),
                "invalid scheduled endpoint");
        return plan.steps[loc.step].nodes[loc.offset];
    };
    Edges restored;
    for (const auto& e : plan.edges) {
        require(std::tie(e.from.step, e.from.offset) < std::tie(e.to.step, e.to.offset),
                "schedule violates a dependency");
        restored.push_back({original(e.from), original(e.to), e.hazard, e.slot});
    }
    auto expected = dag.edges;
    std::sort(restored.begin(), restored.end(), edge_less);
    std::sort(expected.begin(), expected.end(), edge_less);
    require(restored == expected, "scheduled dependencies differ from the DAG");
}

RoundCounts count_round(const Plan& plan) {
    RoundCounts counts;
    for (const auto& step : plan.steps) {
        switch (step.kind) {
        case StepKind::Graph: ++counts.launches; break;
        case StepKind::EagerCopy: ++counts.eager_copies; break;
        case StepKind::Host: ++counts.host_barriers; break;
        }
    }
    return counts;
}

} // namespace graph_fuser
