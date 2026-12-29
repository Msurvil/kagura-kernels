// SPDX-License-Identifier: MIT
#include <adl/thermal_simulator.hpp>

#include <algorithm>
#include <bit>
#include <stdexcept>

namespace adl::thermal {
namespace {

// Use the high 52 random bits as the significand of a binary64 in [1,2).
// The mapping to [-1,1) is reproducible across standard library vendors.
constexpr double signed_unit(std::uint64_t bits) noexcept {
    return 2.0 * std::bit_cast<double>(0x3ff0000000000000ULL | (bits >> 12)) - 3.0;
}

static_assert(signed_unit(0) == -1.0);

} // namespace

Simulator::Simulator(Profile profile, std::uint64_t seed) {
    set_profile(profile);
    reset(seed);
}

void Simulator::set_profile(Profile p) {
    // Keep all products finite and the rounded byte count representable even
    // for UINT32_MAX workers and the largest positive noise excursion.
    if (!(p.floor_mhz >= 1.0 && p.floor_mhz <= p.turbo_mhz &&
          p.turbo_mhz <= 1e6 && p.droop_mhz >= 0.0 && p.droop_mhz <= 1e6 &&
          p.response > 0.0 && p.response <= 1.0 &&
          p.bytes_per_cycle > 0.0 && p.bytes_per_cycle <= 1e6 &&
          p.bandwidth_gb_s > 0.0 && p.bandwidth_gb_s <= 1e9 &&
          p.jitter >= 0.0 && p.jitter <= 0.5)) {
        throw std::invalid_argument("invalid synthetic thermal profile");
    }
    profile_ = p;
}

void Simulator::reset(std::uint64_t seed) noexcept {
    mhz_ = profile_.turbo_mhz;
    state_ = seed;
}

Round Simulator::next(std::uint32_t workers) {
    if (!workers) {
        throw std::invalid_argument("a simulated round needs workers");
    }
    const auto& p = profile_;
    const double extra = workers > p.knee_workers ? workers - p.knee_workers : 0;
    const double target = std::max(p.floor_mhz, p.turbo_mhz - p.droop_mhz * extra * extra);
    mhz_ += p.response * (target - mhz_);

    state_ = state_ * 6364136223846793005ULL + 1442695040888963407ULL;
    const double compute = workers * mhz_ * p.bytes_per_cycle / 1000.0;
    const double rate = std::min(compute, p.bandwidth_gb_s) * (1.0 + p.jitter * signed_unit(state_));
    constexpr std::uint64_t ns = 1'000'000;
    const auto bytes = static_cast<std::uint64_t>(std::max(1.0, rate * ns + 0.5));
    return {workers, bytes, ns, mhz_};
}

} // namespace adl::thermal
