// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>

namespace makespan {

// Decimal GB/s. Zero marks an unavailable device.
struct Bandwidth {
    double cpu_gbps{35.0};
    double pcie_gbps{24.0};
    double nvme_gbps{7.0};
};

using Count = std::uint64_t;

struct Layer {
    std::uint32_t vram_hits{};
    std::uint32_t ram_hits{};
    std::uint32_t nvme_misses{};
    std::uint64_t expert_bytes{}; // Same size for every active expert in this layer.
    Bandwidth bandwidth{};
    double cpu_launch_us{};
    double gpu_launch_us{};
    double h2d_overlap_factor{}; // Fraction of H2D cost hidden, in [0, 1].
    double gpu_compute_us_per_expert{};

    [[nodiscard]] constexpr Count cold() const noexcept {
        return Count{ram_hits} + nvme_misses;
    }
};

struct Split {
    Count k_cpu{};
    Count cpu_ram{};
    Count cpu_nvme{};
    Count gpu_ram{};
    Count gpu_nvme{}; // All VRAM hits implicitly remain on the GPU.
    double pct{};    // 100 * k_cpu / cold(), zero for an empty cold set.
    double gpu_us{};
    double cpu_us{};
    double makespan_us{};
};

inline constexpr double tie_epsilon_us = 1e-9;

// First k attaining min(makespan_us) + tie_epsilon_us or better.
// If no schedule is feasible, returns k=0 and infinite makespan.
[[nodiscard]] Split solve_layer_split(const Layer& layer);
[[nodiscard]] Split evaluate_layer_split(const Layer& layer, Count k_cpu);
[[nodiscard]] Count count_for_pct(Count cold, double pct);

} // namespace makespan
