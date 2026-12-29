// SPDX-License-Identifier: MIT
#pragma once

#include "makespan/splitter.hpp"

#include <array>
#include <cstdint>
#include <string_view>

namespace workloads {

struct Regime {
    std::string_view name;
    makespan::Bandwidth rates;
    std::uint32_t disk_pct;
    double variation{0.2};
};

inline constexpr std::array regimes{
    Regime{"Balanced", {28, 28, 8}, 5},
    Regime{"PCIe limited", {48, 12, 7}, 4},
    Regime{"CPU limited", {12, 44, 9}, 4},
    Regime{"NVMe heavy", {35, 24, 7}, 26},
    Regime{"Changing links", {32, 25, 8}, 6, 1.2},
};

using Trace = std::array<makespan::Layer, 40>;

// A batch of 100 active experts per layer. Sweep 20% to 95% VRAM hits
// and back. Link contention and the fraction of cold reads also vary.
inline Trace trace(const Regime& regime) {
    Trace result{};
    for (std::uint32_t i = 0; i < result.size(); ++i) {
        auto& l = result[i];
        const auto ramp = i < 20 ? i : 39 - i;
        l.vram_hits = 20 + (75 * ramp + 9) / 19;
        const auto cold = 100 - l.vram_hits;
        const auto fraction = regime.disk_pct + i % 5 - 2;
        l.nvme_misses = (cold * fraction + 50) / 100;
        l.ram_hits = cold - l.nvme_misses;
        l.expert_bytes = 1U << 20;
        l.bandwidth = regime.rates;
        const double drift = static_cast<double>(ramp) / 19.0 - 0.5;
        l.bandwidth.cpu_gbps *= 1.0 + regime.variation * drift;
        l.bandwidth.pcie_gbps *= 1.0 - regime.variation * drift;
        l.bandwidth.nvme_gbps *= 1.0 + 0.1 * drift;
        l.cpu_launch_us = 20.0;
        l.gpu_launch_us = 8.0;
        l.h2d_overlap_factor = 0.15;
        l.gpu_compute_us_per_expert = 3.0;
    }
    return result;
}

} // namespace workloads
