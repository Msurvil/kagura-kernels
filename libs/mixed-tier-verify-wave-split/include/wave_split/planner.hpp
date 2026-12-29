#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>

namespace wave_split {

inline constexpr std::size_t max_tokens = 8;
using ExpertId = std::uint32_t;
using TokenMask = std::uint8_t;

struct Batch {
    std::span<const ExpertId> routes;  // Token-major, with top_k entries per token.
    std::size_t tokens = 5;
    std::size_t top_k = 8;
    std::span<const ExpertId> resident{};  // Pinned outside the dynamic slot budget.
};

enum class Algorithm { token_order, frequency, set_cover };
enum class Status { ok, invalid_tokens, invalid_top_k, invalid_shape, zero_slots, invalid_algorithm };

struct Group {
    ExpertId expert;
    TokenMask tokens;  // Bit i denotes token i. Duplicate routes give a single bit.
};

struct Assignment {
    ExpertId expert;
    TokenMask tokens;
    bool fetch;  // False keeps this expert in its previous physical slot.
    std::uint32_t slot;
};

struct Wave {
    std::span<const Assignment> assignments;
    std::size_t fetches;
};

// All views borrow the planner's storage until its next split or destruction.
struct Plan {
    Status status;
    std::span<const Group> resident{};
    std::span<const Wave> waves{};
    std::size_t pairs = 0;
    std::size_t cold_experts = 0;
    std::size_t fetches = 0;

    [[nodiscard]] constexpr std::size_t reloads() const noexcept {
        return fetches - cold_experts;
    }
};

namespace detail {

using Index = std::uint32_t;
struct Vertex {
    Group group;
    bool pinned;
    Index last_assignment;
};

struct Workspace {
    std::span<Index> table;
    std::span<Vertex> vertices;
    std::span<Index> order;
    std::span<bool> occupied;
    std::span<Group> hits;
    std::span<Assignment> assignments;
    std::span<Wave> waves;
};

Plan split(Batch batch, std::size_t slots, Algorithm algorithm, Workspace work) noexcept;

}  // namespace detail

// MaxTopK bounds storage only. A token may span any number of waves.
template<std::size_t MaxTopK = 32>
class Planner {
    static_assert(MaxTopK > 0);
    static_assert(MaxTopK <= (std::numeric_limits<detail::Index>::max)() / max_tokens);
    static_assert(MaxTopK <= (std::numeric_limits<std::size_t>::max)() / (4 * max_tokens));
    static constexpr auto capacity = max_tokens * MaxTopK;

    std::array<detail::Index, std::bit_ceil(2 * capacity)> table_;
    std::array<detail::Vertex, capacity> vertices_;
    std::array<detail::Index, capacity> order_;
    std::array<bool, capacity> occupied_;
    std::array<Group, capacity> hits_;
    std::array<Assignment, capacity> assignments_;
    std::array<Wave, capacity> waves_;

public:
    Planner() = default;
    Planner(const Planner&) = delete;
    Planner& operator=(const Planner&) = delete;

    [[nodiscard]] Plan split(Batch batch, std::size_t dyn_vram,
                             Algorithm algorithm = Algorithm::set_cover) & noexcept {
        if (batch.tokens == 0 || batch.tokens > max_tokens) {
            return {Status::invalid_tokens};
        }
        if (batch.top_k == 0 || batch.top_k > MaxTopK) {
            return {Status::invalid_top_k};
        }
        if (batch.routes.size() != batch.tokens * batch.top_k) {
            return {Status::invalid_shape};
        }
        if (dyn_vram == 0) {
            return {Status::zero_slots};
        }
        return detail::split(batch, dyn_vram, algorithm,
                             {table_, vertices_, order_, occupied_, hits_, assignments_, waves_});
    }
};

}  // namespace wave_split
