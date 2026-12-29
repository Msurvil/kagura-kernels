#pragma once

#include "warm_seeder/seeder.hpp"

#include <array>
#include <cstddef>
#include <optional>
#include <span>

namespace warm_seeder {

inline constexpr std::size_t replay_horizon = 32;

struct DecodeTrace {
    std::size_t top_k;
    std::span<const ExpertId> ids; // [step][layer][rank], rank varies fastest
};

struct SteadyState {
    double min_hit_rate = 0.9;
    std::size_t consecutive_steps = 4;
};

struct ReplayStats {
    std::size_t steps = 0;
    std::size_t requests = 0;
    std::size_t misses = 0;
    std::size_t cold_misses = 0; // misses on the first decode access to a (layer, expert)
    std::array<std::size_t, replay_horizon> misses_by_step{};
    std::optional<std::size_t> steps_to_steady;

    double hit_rate() const noexcept;
};

struct ReplayResult {
    ReplayStats cold;
    ReplayStats frequency;
    ReplayStats weighted;
};

// All three policies use the per-layer dynamic capacities of the supplied plan.
ReplayResult replay(const WarmSeeder& seeder, const Histogram& histogram,
                    const SeedPlan& weighted, DecodeTrace trace,
                    SteadyState steady = {});

} // namespace warm_seeder
