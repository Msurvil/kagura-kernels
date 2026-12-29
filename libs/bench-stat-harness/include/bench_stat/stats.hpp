#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace bench_stat {

using Samples = std::vector<double>;
using SampleView = std::span<const double>;

struct Interval {
    double low, high;
    bool operator==(const Interval&) const = default;
};

struct BootstrapOptions {
    std::size_t resamples = 2000;
    std::uint64_t seed = 0x6273746174ULL;
};

struct SampleStats {
    std::size_t count;
    double min, max, mean, stddev, median, p90, p95, p99, iqr, mad, cv_percent;
    Interval median_ci, mean_ci;
};

// Linear interpolation at (n-1)*p. Inputs need not be sorted.
double quantile(SampleView samples, double p);
SampleStats summarize(SampleView samples, BootstrapOptions options = {});

enum class FilterMode { none, percentile, mad, percentile_and_mad };

struct FilterOptions {
    FilterMode mode = FilterMode::none;
    double lower = 0.01;
    double upper = 0.99;
    double mad_multiplier = 3.5; // in units of normal-consistent MAD
};

// Preserves measurement order. In combined mode, trim percentiles first.
Samples filter_samples(SampleView samples, FilterOptions options);

struct MannWhitneyResult {
    double u;           // number of baseline > candidate pairs, counting ties as 1/2
    double z;           // signed, with continuity and tie corrections
    double p_value;     // two-sided normal approximation
    double shift;       // Hodges-Lehmann, candidate minus baseline
    std::optional<double> exact_p_value; // two-sided conditional permutation test, N <= 32
};

MannWhitneyResult mann_whitney_u(SampleView baseline, SampleView candidate);

} // namespace bench_stat
