#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <optional>
#include <span>
#include <vector>

namespace spec_sim {

inline constexpr std::size_t max_depth = 8;
using Acceptance = std::array<double, max_depth>;

// All parents at level i expand to the same number of children.
// An empty tree represents target-only decoding.
class Tree {
public:
    Tree() = default;
    explicit Tree(std::span<const unsigned> children);
    Tree(std::initializer_list<unsigned> children)
        : Tree(std::span<const unsigned>(children.begin(), children.size())) {}

    [[nodiscard]] std::span<const unsigned> children() const noexcept {
        return {children_.data(), depth_};
    }
    [[nodiscard]] unsigned depth() const noexcept { return depth_; }
    [[nodiscard]] unsigned width() const noexcept { return width_; }
    [[nodiscard]] unsigned positions() const noexcept { return positions_; }
    bool operator==(const Tree&) const = default;

private:
    std::array<unsigned, max_depth> children_{};
    unsigned depth_ = 0;
    unsigned width_ = 1;
    unsigned positions_ = 1; // Include the root for the target's next-token prediction.
};

struct TreeLimits {
    unsigned depth = max_depth;
    unsigned children = 3;
    unsigned width = 8;
    unsigned positions = 32;
};

// Cold path. The returned grid contains speculative trees only.
[[nodiscard]] std::vector<Tree> enumerate_trees(TreeLimits limits = {});

struct Memory {
    std::uint64_t ceiling_bytes;
    std::uint64_t fixed_bytes; // Include KV cache and peak workspace.
    std::uint64_t draft_base_bytes;
    std::uint64_t target_slot_bytes;
    std::uint64_t draft_slot_bytes;
    std::uint64_t min_target_slots = 0;
    std::uint64_t max_target_slots = std::numeric_limits<std::uint64_t>::max();
};

struct VerifyLatency {
    double base_us;
    double per_lost_target_slot_us = 0;
};

struct DraftLatency {
    double step_us;
    double extra_node_us = 0;
};

enum class VerifyAxis { positions, width };

struct Hardware {
    Memory memory;
    std::span<const VerifyLatency> verify; // Indexed by positions - 1 or width - 1.
    std::span<const DraftLatency> draft;   // Indexed by draft slots S.
    VerifyAxis axis = VerifyAxis::positions;
};

struct Allocation {
    std::size_t draft_slots;
    std::uint64_t target_slots;
    std::uint64_t lost_target_slots;
    std::uint64_t used_bytes;
};

struct Plan {
    Tree tree;
    Allocation allocation;
    double expected_tokens;
    double draft_us;
    double verify_us;
    double tokens_per_second;
};

// Keep the latency arrays alive and unchanged while using the model.
class Model {
public:
    Model(Hardware hardware, Acceptance acceptance);

    [[nodiscard]] const Hardware& hardware() const noexcept { return hardware_; }
    [[nodiscard]] const Acceptance& acceptance() const noexcept { return acceptance_; }
    [[nodiscard]] Plan baseline() const noexcept;
    [[nodiscard]] std::optional<Allocation> allocate(std::size_t draft_slots) const noexcept;
    // Returns nullopt for infeasible budgets and unmeasured tree sizes.
    [[nodiscard]] std::optional<Plan> evaluate(const Tree& tree, std::size_t draft_slots) const;

private:
    Hardware hardware_;
    Acceptance acceptance_;
    Allocation target_only_;
};

} // namespace spec_sim
