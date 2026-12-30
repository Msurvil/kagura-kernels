#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace glp {

enum class Layout : std::uint8_t { row, column, blocked };

// Use one mask per node. All blocked layouts in a graph share a tile format.
enum class Allowed : std::uint8_t { row = 1, column = 2, blocked = 4, all = 7 };

constexpr Allowed operator|(Allowed a, Allowed b) noexcept {
    return static_cast<Allowed>(static_cast<unsigned>(a) | static_cast<unsigned>(b));
}

struct Edge {
    std::size_t from;
    std::size_t to;
    std::uint64_t bytes;
};

enum class Objective { transposes, bytes };

struct Cost {
    std::size_t transposes = 0;
    std::uint64_t bytes = 0;
    friend bool operator==(Cost, Cost) = default;
};

struct Limits {
    std::size_t max_states = 1u << 18;
    std::size_t max_trace_entries = 1u << 22;
};

class Workspace;

// Compile a topologically numbered DAG once. The plan owns all graph data.
class Plan {
public:
    Plan(std::span<const Allowed> nodes, std::span<const Edge> edges, Limits limits = {});

    [[nodiscard]] std::size_t node_count() const noexcept { return steps_.size(); }
    [[nodiscard]] std::size_t peak_states() const noexcept { return peak_; }
    [[nodiscard]] std::size_t trace_entries() const noexcept { return trace_size_; }

    // Writes one layout per node. Break ties with the other cost component.
    // Each concurrent solve needs its own workspace and output.
    [[nodiscard]] Cost solve(std::span<Layout> output, Workspace& workspace,
                             Objective objective = Objective::transposes) const;

private:
    struct Choices {
        std::array<Layout, 3> values{};
        std::size_t count = 0;
    };

    struct Input {
        std::uint64_t bytes;
        std::size_t stride;
        Choices choices;
    };

    struct Step {
        Choices choices;
        std::size_t inputs_end = 0;
        std::size_t survivors = 1;
        std::size_t stride = 0;
        std::size_t states = 1;
    };

    std::vector<Input> inputs_;
    std::vector<Step> steps_;
    std::size_t peak_ = 1;
    std::size_t trace_size_ = 0;
};

// Storage for rolling costs and reconstruction. Reusable across compatible plans.
class Workspace {
public:
    explicit Workspace(const Plan& plan);

private:
    friend class Plan;
    struct Decision {
        std::size_t previous;
        Layout layout;
    };
    std::vector<Cost> first_;
    std::vector<Cost> second_;
    std::vector<Decision> trace_;
};

} // namespace glp
