#pragma once

#include <cstddef>
#include <span>
#include <variant>
#include <vector>

namespace graph_fuser {

inline constexpr std::size_t layer_count = 40;
using NodeId = std::size_t;

enum class Kernel { Post, Pre };
struct KernelNode {
    Kernel kernel;
    std::size_t layer; // post(l) and pre(l+1) use the same parameter row.
};
struct MemcpyD2H {};
struct MemcpyH2D {};
struct HostBarrier {
    std::size_t layer; // CPU routing consumes and rewrites the pinned staging buffer.
};
using Node = std::variant<KernelNode, MemcpyD2H, MemcpyH2D, HostBarrier>;

enum class BufferSlot { State, Parameters, Outbound, Staging, Inbound, None };
enum class Hazard { RAW, WAR, WAW, Control };
struct Dependency {
    NodeId from, to;
    Hazard hazard;
    BufferSlot slot;
    bool operator==(const Dependency&) const = default;
};

// Node IDs encode the original program order for inferring buffer hazards.
// Additional control dependencies may further constrain independent operations.
struct Dag {
    std::vector<Node> nodes;
    std::vector<Dependency> edges;
};

std::vector<Dependency> infer_dependencies(std::span<const Node> nodes);
Dag make_decode_dag(std::size_t route_every = 0);
std::vector<NodeId> topological_order(const Dag& dag);
void validate_dag(const Dag& dag);

enum class Mode { Split, Fused };
enum class StepKind { Graph, EagerCopy, Host };
struct Step {
    StepKind kind;
    std::vector<NodeId> nodes;
};

struct Location {
    std::size_t step, offset;
    bool operator==(const Location&) const = default;
};

// Same-step edges stay within a graph. Cross-step edges use stream order
// or an explicit host fence. Retain the original slot even on parallel edges.
struct ScheduledEdge {
    Location from, to;
    Hazard hazard;
    BufferSlot slot;
};

struct Plan {
    Mode mode;
    std::vector<Step> steps;
    std::vector<ScheduledEdge> edges;
};

Plan split_graph_islands(const Dag& dag);
Plan fuse_graph_islands(const Dag& dag);
void validate_plan(const Dag& dag, const Plan& plan);

struct RoundCounts {
    std::size_t launches{}, eager_copies{}, host_barriers{};
    std::size_t submissions() const { return launches + eager_copies; }
    std::size_t submission_gaps() const { return submissions() ? submissions() - 1 : 0; }
    std::size_t host_syncs() const { return host_barriers + 1; } // Includes result readiness.
};
RoundCounts count_round(const Plan& plan);

} // namespace graph_fuser
