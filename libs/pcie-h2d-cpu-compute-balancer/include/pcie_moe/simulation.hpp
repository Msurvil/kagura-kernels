#pragma once

#include <pcie_moe/balancer.hpp>

namespace pcie_moe::sim {

struct Hardware {
    Rates rates{};
    double nvme_gbps = 7.0;
    double nvme_latency_ns = 50'000.0;
    double cpu_launch_ns = 28'000.0;
    double copy_launch_ns = 2'500.0;
    double gpu_launch_ns = 3'500.0;
};

struct Layer {
    Workload work{};
    Hardware hardware{};
};

struct Optimum {
    double alpha;
    double makespan_ns;
};

enum class Scenario { steady, dma, thermal, combined };

inline constexpr std::size_t onset = 12;
inline constexpr std::size_t recovery = 40;
inline constexpr std::size_t rounds = 64;

// Each round visits all 40 layers in order. A barrier follows every layer.
[[nodiscard]] Layer fixture(Scenario scenario, std::size_t round, std::size_t layer);
[[nodiscard]] Timings execute(const Layer& layer, double alpha);
[[nodiscard]] Optimum oracle(const Layer& layer);

// Independent, bounded relative errors in the five measured durations.
[[nodiscard]] Timings noisy(Timings t, std::uint32_t seed, double amplitude = 0.0015);

} // namespace pcie_moe::sim
