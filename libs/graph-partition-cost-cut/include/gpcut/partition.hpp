#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace gpcut {

using Cost = std::uint64_t;
using Index = std::size_t;
inline constexpr Index unpinned = static_cast<Index>(-1);

struct Edge {
    Index from;
    Index to;
    Cost bytes;
};

// Each row in compute gives one operator's cost on devices [0, devices).
// Edges are directed for DAG validation. Each crossing incurs one transfer.
struct Graph {
    Index devices;
    std::span<const Cost> compute;
    std::span<const Edge> edges;
    Cost cost_per_byte = 1;
    std::span<const Index> pins{};  // Empty, or one device / unpinned per row.
};

enum class Status {
    ok,
    invalid_shape,
    invalid_device,
    invalid_edge,
    cycle,
    insufficient_workspace,
    overflow
};

struct Result {
    Status status;
    Cost compute_cost{};
    Cost transfer_bytes{};
    Cost transfer_cost{};
    Cost total_cost{};
    Index cut_edges{};

    [[nodiscard]] explicit operator bool() const noexcept { return status == Status::ok; }
};

class Workspace {
public:
    // All scratch storage is allocated here. Use a separate workspace per thread.
    Workspace(Index max_nodes, Index max_edges);

    // Exact for two devices, alpha-expansion for more. Outputs must have length
    // nodes and devices, respectively, and overlap neither each other nor the
    // inputs. Both stay unchanged on error.
    [[nodiscard]] Result partition(Graph graph, std::span<Index> placement,
                                   std::span<Cost> device_compute) noexcept;

private:
    struct Vertex {
        Index first;
        Index current;
        Index level;
        Index device;
    };
    struct Arc {
        Index to;
        Index next;
        Cost capacity;
    };

    std::vector<Vertex> vertices_;
    std::vector<Arc> arcs_;
    std::vector<Index> scratch_;
    Index max_edges_;
    Index used_ = 0;

    void reset(Index count) noexcept;
    void connect(Index from, Index to, Cost capacity) noexcept;
    bool acyclic(Index nodes, std::span<const Edge> edges) noexcept;
    bool layers(Index source, Index sink) noexcept;
    void blocking_flow(Index source, Index sink) noexcept;
    bool expand(Graph graph, Index nodes, Index target) noexcept;
    Result measure(Graph graph, Index nodes) const noexcept;
};

} // namespace gpcut
