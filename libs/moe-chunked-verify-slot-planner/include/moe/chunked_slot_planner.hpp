#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>

namespace moe {

using ExpertId = std::uint32_t;
using Slot = std::size_t;
inline constexpr ExpertId empty_expert = std::numeric_limits<ExpertId>::max();
inline constexpr Slot no_slot = std::numeric_limits<Slot>::max();
inline constexpr std::size_t max_tokens = 8;
inline constexpr std::size_t max_top_k = 8;
inline constexpr std::size_t max_routes = max_tokens * max_top_k;

struct Batch {
    std::size_t tokens{};
    std::size_t top_k{};
    std::array<std::array<ExpertId, max_top_k>, max_tokens> expert_ids{};
};

// Each nonempty table is indexed by expert ID. CPU placement takes priority.
// Permanent and dynamic slot numbers belong to separate address spaces.
struct Placement {
    std::span<const Slot> hi_core{};             // no_slot for a non-core expert
    std::span<const std::uint8_t> cpu_offload{}; // nonzero for CPU
};

enum class Kind : std::uint8_t { core, cpu, hit, load };

struct Assignment {
    std::uint64_t token_k_mask; // bit (token * batch.top_k + k)
    Slot slot;                  // no_slot for CPU
    ExpertId expert;
    Kind kind;
};

enum class Status { ok, invalid_shape, invalid_expert, no_dynamic_slots };

struct Resident {
    Slot slot;
    ExpertId expert;
};

class Plan;

// The supplied storage is exclusive to this cache and must outlive it.
// Its length is S_reusable. The cache starts empty, ordered LRU to MRU.
class DynamicCache {
public:
    explicit DynamicCache(std::span<Resident> storage) noexcept;
    DynamicCache(const DynamicCache&) = delete;
    DynamicCache& operator=(const DynamicCache&) = delete;

    // Seed existing residents in LRU-to-MRU order. Reject duplicate slots or IDs.
    [[nodiscard]] bool seed(Slot slot, ExpertId expert) noexcept;
    [[nodiscard]] std::span<const Resident> entries() const noexcept { return entries_; }

    // Apply only a successful plan made against this unchanged cache, once
    // execution has completed. No physical transfers are performed here.
    void commit(const Plan& plan) noexcept;

private:
    std::span<Resident> entries_;
};

class Plan {
public:
    [[nodiscard]] std::size_t hit_count() const noexcept { return hits_; }
    [[nodiscard]] std::size_t miss_count() const noexcept { return misses_; }
    [[nodiscard]] std::size_t wave_count() const noexcept { return waves_; }
    [[nodiscard]] std::span<const Assignment> wave(std::size_t index) const noexcept;

private:
    friend class DynamicCache;
    friend Status plan_layer(const Batch&, Placement, const DynamicCache&, Plan&) noexcept;

    std::array<Assignment, max_routes> work_{};
    std::size_t fixed_{};
    std::size_t hits_{};
    std::size_t misses_{};
    std::size_t capacity_{};
    std::size_t waves_{};
};

// No allocation or cache mutation. On error the output has zero waves.
// Finish all consumers of one wave before loading the next wave's slots.
[[nodiscard]] Status plan_layer(const Batch& batch, Placement placement,
                                const DynamicCache& cache, Plan& out) noexcept;

} // namespace moe
