// SPDX-License-Identifier: MIT
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace router_fused {

inline constexpr int hidden = 5120;
inline constexpr int max_tokens = 8;
inline constexpr int max_experts = 384;
inline constexpr int current_k = 6;
inline constexpr int max_peek_k = 8;

enum class ScoringMode : std::uint32_t { Softmax, SigmoidBias };

struct Router {
    const float* matrix{};  // [experts, hidden], row-major
    ScoringMode mode{ScoringMode::Softmax};
    const float* correction_bias{};  // optional [experts], SigmoidBias ranking only
    float routed_scaling_factor{1.0f};
};

struct Request {
    const float* inputs{};  // [tokens, hidden], row-major, shared by the routers
    Router current{};
    Router peek{};
    int tokens{1};
    int experts{max_experts};
    int k_peek{current_k};
};

struct alignas(8) Route {
    std::uint32_t expert_id;
    float weight;
};

// One producer, one outstanding batch. Keep the polling word on its own cache line.
struct alignas(64) Mailbox {
    alignas(64) std::uint32_t sequence{};
    alignas(64) Route routes[max_tokens * (current_k + max_peek_k)]{};

    [[nodiscard]] std::uint32_t acquire() const noexcept {
        return std::atomic_ref<const std::uint32_t>(sequence).load(std::memory_order_acquire);
    }
};

static_assert(sizeof(Route) == 8 && offsetof(Route, weight) == 4);
static_assert(offsetof(Mailbox, routes) == 64 && std::is_trivially_copyable_v<Mailbox>);
static_assert(std::atomic_ref<std::uint32_t>::is_always_lock_free);

[[nodiscard]] bool valid(const Request& request) noexcept;

// Uses host pointers. On success the packed prefix is [tokens, 6 + k_peek],
// current first, and the sequence advances once (zero is reserved for startup).
[[nodiscard]] bool route_cpu(const Request& request, Mailbox& mailbox) noexcept;

}  // namespace router_fused
