#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

namespace gef {

using Id = std::uint32_t;
inline constexpr Id none = UINT32_MAX;

enum class Kind : std::uint8_t { input, elementwise, barrier };

struct Node {
    Kind kind = Kind::elementwise;
    Id domain = 0;       // Equal keys promise compatible iteration spaces.
    bool output = false; // Keep this value even if all consumers are fused.
};

struct Edge {
    Id from;
    Id to;
};

struct Options {
    Id max_group_size = 64;
    bool vertical = true;
    bool horizontal = true;
};

enum class Status { ok, capacity_exceeded, invalid_options, invalid_node, invalid_edge, cycle };

// Views borrow planner storage until the next plan() call or planner destruction.
struct Plan {
    Status status;
    std::span<const Id> group_of{};
    std::span<const Id> order{};
    std::span<const Id> offsets{};
    std::span<const Id> idom{};
    std::span<const Id> ipdom{};
    // Indexed by node. Local values use none, graph outputs use group_count().
    std::span<const Id> last_use{};
    Id vertical_merges = 0;
    Id horizontal_merges = 0;

    [[nodiscard]] Id group_count() const noexcept {
        return offsets.empty() ? 0 : static_cast<Id>(offsets.size() - 1);
    }
    [[nodiscard]] std::span<const Id> members(Id group) const noexcept {
        if (group >= group_count()) return {};
        return order.subspan(offsets[group], offsets[group + 1] - offsets[group]);
    }
};

class Planner {
public:
    // Capacities must be below none. All workspace is allocated here.
    Planner(std::size_t max_nodes, std::size_t max_edges);
    ~Planner();
    Planner(const Planner&) = delete;
    Planner& operator=(const Planner&) = delete;

    // Node IDs are indices into nodes. Edges may be repeated and in any order.
    [[nodiscard]] Plan plan(std::span<const Node> nodes, std::span<const Edge> edges,
                            Options options = {}) noexcept;

private:
    struct Workspace;
    std::unique_ptr<Workspace> workspace_;
};

} // namespace gef
