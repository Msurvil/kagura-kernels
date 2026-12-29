#pragma once

#include <bitset>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace ecore {

// Windows processor group g, bit b maps to 64*g + b. Linux uses the CPU ID.
inline constexpr std::size_t group_width = 64;
inline constexpr std::size_t max_logical_cpus = 64 * group_width;
using CpuMask = std::bitset<max_logical_cpus>;

struct Core {
    std::uint32_t efficiency_class; // Larger values indicate higher performance.
    std::vector<std::size_t> logical_cpus;
};

class Topology {
public:
    // Accepts raw physical cores in any order. All IDs must be unique.
    explicit Topology(std::vector<Core> cores);
    static Topology detect();
    static Topology synthetic(std::size_t performance, std::size_t efficiency = 0,
                              std::size_t threads_per_p = 1, std::size_t threads_per_e = 1);

    // The highest class is the performance tier. Each tier is ordered by
    // the lowest logical CPU ID belonging to each physical core.
    [[nodiscard]] std::span<const Core> performance_cores() const noexcept;
    [[nodiscard]] std::span<const Core> efficiency_cores() const noexcept;
    [[nodiscard]] std::size_t logical_count() const noexcept { return logical_count_; }

private:
    std::vector<Core> cores_;
    std::size_t performance_count_ = 0;
    std::size_t logical_count_ = 0;
};

} // namespace ecore
