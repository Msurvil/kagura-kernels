#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>

namespace dualram {

inline constexpr std::uint64_t MiB = 1ULL << 20;
inline constexpr std::uint64_t GiB = 1ULL << 30;

struct Topology {
    std::uint32_t num_layers;
    std::uint32_t num_experts;
    std::uint32_t top_k;
    void validate() const;
    [[nodiscard]] std::size_t requests_per_round() const;
};

struct Model {
    Topology topology;
    std::uint64_t mid_bytes;
    std::uint64_t low_bytes;
    std::uint64_t host_budget_bytes = 50 * GiB;
    std::uint64_t vram_budget_bytes = std::numeric_limits<std::uint64_t>::max();
};

enum class Policy { LRU, SLRU };

struct HostSplit {
    std::uint32_t mid;
    std::uint32_t low;
    bool operator==(const HostSplit&) const = default;
};

struct LayerConfig {
    std::uint32_t core_slots{};
    std::uint32_t dynamic_slots{};
    HostSplit host{};
    Policy dynamic_policy = Policy::LRU;
    Policy mid_policy = Policy::LRU;
    Policy low_policy = Policy::LRU;
};

struct Request {
    std::uint32_t layer;
    std::uint32_t expert_id;
    bool operator==(const Request&) const = default;
};

enum class Tier : std::uint8_t { FastCoreMid, FastDynLow, HostMid, HostLow, ColdMiss };
inline constexpr std::size_t tier_count = 5;
constexpr std::size_t index(Tier tier) noexcept { return static_cast<std::size_t>(tier); }

struct Counters {
    std::array<std::uint64_t, tier_count> counts{};
    std::uint64_t cold_mid_reads{};
    [[nodiscard]] std::uint64_t total() const noexcept;
    [[nodiscard]] std::uint64_t misses() const noexcept { return counts[index(Tier::ColdMiss)]; }
    [[nodiscard]] std::uint64_t hits() const noexcept { return total() - misses(); }
    bool operator==(const Counters&) const = default;
};

struct Usage {
    std::uint32_t occupied;
    std::uint32_t capacity;
    std::uint64_t used_bytes;
    std::uint64_t reserved_bytes;
};

enum class RouteStatus { Ok, InvalidRequest, OutputSizeMismatch, CounterOverflow };

// One mutable router per independent stream. All storage is acquired at construction.
class Router {
public:
    Router(Model model, LayerConfig uniform);
    Router(Model model, std::span<const LayerConfig> layers);
    ~Router();
    Router(const Router&) = delete;
    Router& operator=(const Router&) = delete;

    // Errors leave both the router and the output buffer unchanged.
    [[nodiscard]] RouteStatus route_batch(std::span<const Request> requests) noexcept;
    [[nodiscard]] RouteStatus route_batch(std::span<const Request> requests,
                                          std::span<Tier> output) noexcept;
    void reset() noexcept;
    void clear_counters() noexcept;
    [[nodiscard]] const Counters& counters() const noexcept;
    [[nodiscard]] std::uint64_t cold_bytes() const;
    [[nodiscard]] Usage usage(std::uint32_t layer, Tier tier) const;
    [[nodiscard]] bool contains(Request request, Tier tier) const;
    [[nodiscard]] bool audit() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace dualram
