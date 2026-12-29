// SPDX-License-Identifier: MIT
#pragma once

#include <adl/thermal.hpp>

namespace adl::thermal {

// Synthetic load model, in MHz, useful bytes/cycle/worker, and decimal GB/s.
// Each call to next() spans one simulated millisecond.
struct Profile {
    double turbo_mhz = 4000.0;
    double floor_mhz = 1200.0;
    std::uint32_t knee_workers = 12;
    double droop_mhz = 60.0; // multiplied by the square of workers above knee
    double response = 0.5;   // fraction of remaining clock gap closed per round
    double bytes_per_cycle = 1.0;
    double bandwidth_gb_s = 100.0;
    double jitter = 0.005;   // uniform relative throughput noise
};

class Simulator {
public:
    explicit Simulator(Profile profile = {}, std::uint64_t seed = 1);

    // Change load/cooling conditions without resetting clock or random stream.
    void set_profile(Profile profile);
    void reset(std::uint64_t seed = 1) noexcept;
    [[nodiscard]] Round next(std::uint32_t workers);

private:
    Profile profile_;
    double mhz_ = 0.0;
    std::uint64_t state_ = 0;
};

} // namespace adl::thermal
