#pragma once

#include "tier_replay/cache.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace tier_replay {

struct Workload {
    std::string name;
    Trace trace;
};

Trace zipfian_stationary(std::size_t events, std::size_t items,
                         double exponent = 1.1, std::uint64_t seed = 1);
Trace phase_shift_drifting(std::size_t events, std::size_t items,
                           std::size_t phase_length = 1000,
                           std::uint64_t seed = 2);
Trace mixed_size_hot_cold(std::size_t events, std::size_t items,
                          std::uint64_t seed = 3);
Trace bursty_scan_pollution(std::size_t events, std::size_t items,
                            std::size_t burst_length = 64,
                            std::uint64_t seed = 4);
std::vector<Workload> deterministic_workloads(std::size_t events = 4096,
                                              std::size_t items = 256,
                                              std::uint64_t seed = 7);

} // namespace tier_replay
