#pragma once

#include "ddr5/kernel.hpp"

#include <array>
#include <functional>
#include <optional>
#include <vector>

namespace ddr5 {

inline constexpr std::array<std::size_t, 10> default_distances{0, 2, 4, 8, 12, 16, 24, 32, 48, 64};

enum class Pattern { stream, columns, indirect };
enum class Tier { L1, L2, L3, DRAM };

struct WorkingSet {
    Tier tier;
    std::size_t bytes;
};

struct CacheModel {
    std::size_t l2_bytes = 2 * 1024 * 1024;
    std::size_t l3_bytes = 30 * 1024 * 1024;
    double dram_latency_ns = 80;
    double dram_bw_gbps = 50; // decimal GB/s
};

struct Prediction {
    double mlp_lines;
    Prefetch initial;
};

Prediction estimate(const CacheModel& cache, std::size_t row_bytes, std::size_t working_set_bytes);

struct PrefetchSweepConfig {
    CacheModel cache;
    std::size_t row_bytes = 1024;
    std::vector<std::size_t> distances{default_distances.begin(), default_distances.end()};
    std::vector<Hint> hints{Hint::T0, Hint::T1, Hint::T2, Hint::NTA, Hint::NONE};
    std::vector<Pattern> patterns{Pattern::stream, Pattern::columns, Pattern::indirect};
    std::vector<WorkingSet> working_sets{
        {Tier::L1, 16 * 1024}, {Tier::L2, 1024 * 1024},
        {Tier::L3, 16 * 1024 * 1024}, {Tier::DRAM, 64 * 1024 * 1024}};
    std::uint32_t seed = 12345;
    std::size_t samples = 3;
    std::size_t min_sample_bytes = 4 * 1024 * 1024;
};

struct Measurement {
    Prefetch choice;
    double ns_per_line;
    double gb_per_second() const noexcept { return line_bytes / ns_per_line; }
};

struct SweepResult {
    Pattern pattern;
    WorkingSet working_set;
    Prediction prediction;
    std::vector<Measurement> measurements;
    Measurement best;
    std::optional<double> predicted_ns_per_line;
};

struct Workers {
    std::size_t count = 1;
    // Called once on each worker before first touch, for each pattern and tier.
    std::function<void(std::size_t)> setup;
};

class PrefetchAutotuner {
public:
    explicit PrefetchAutotuner(PrefetchSweepConfig config = {});
    const PrefetchSweepConfig& config() const noexcept { return config_; }

    // Supply one elapsed ns/line sample per call. Useful for application-specific workloads.
    SweepResult tune(Pattern pattern, WorkingSet set,
                     const std::function<double(Prefetch)>& measure) const;
    std::vector<SweepResult> sweep(const Workers& workers = {}) const;

private:
    PrefetchSweepConfig config_;
};

} // namespace ddr5
