#include "bench_stat/stats.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace bench_stat {
namespace {

void check_samples(SampleView values) {
    if (values.empty() || !std::all_of(values.begin(), values.end(),
                                       [](double x) { return std::isfinite(x); })) {
        throw std::invalid_argument("expected nonempty finite samples");
    }
}

Samples sorted_copy(SampleView values) {
    check_samples(values);
    Samples sorted(values.begin(), values.end());
    std::sort(sorted.begin(), sorted.end());
    return sorted;
}

double percentile(SampleView sorted, double p) {
    const double pos = p * static_cast<double>(sorted.size() - 1);
    const auto i = static_cast<std::size_t>(pos);
    if (i == sorted.size() - 1) return sorted.back();
    return std::lerp(sorted[i], sorted[i + 1], pos - static_cast<double>(i));
}

double select_median(Samples& values) {
    const auto middle = values.begin() + static_cast<std::ptrdiff_t>(values.size() / 2);
    std::nth_element(values.begin(), middle, values.end());
    if (values.size() % 2 != 0) return *middle;
    return std::midpoint(*std::max_element(values.begin(), middle), *middle);
}

double median_deviation(SampleView values, double center) {
    Samples deviations;
    deviations.reserve(values.size());
    for (double value : values) deviations.push_back(std::abs(value - center));
    return select_median(deviations);
}

// Sum deviations from a nearby origin to retain precision for short timings
// on top of a large constant cost.
double average(SampleView values) {
    const double origin = values.front();
    double sum = 0;
    for (double x : values) sum += x - origin;
    if (std::isfinite(sum)) return origin + sum / static_cast<double>(values.size());
    // Avoid overflow of the intermediate sum for very large finite samples.
    double mean = origin;
    for (std::size_t i = 1; i < values.size(); ++i) {
        mean = std::lerp(mean, values[i], 1.0 / static_cast<double>(i + 1));
    }
    return mean;
}

class SplitMix64 {
public:
    explicit SplitMix64(std::uint64_t seed) : state_(seed) {}

    std::size_t index(std::size_t bound) {
        // Reject the incomplete residue cycle. No library-specific distributions.
        const std::uint64_t n = bound;
        const std::uint64_t reject = (std::uint64_t{0} - n) % n;
        std::uint64_t bits;
        do {
            bits = next();
        } while (bits < reject);
        return static_cast<std::size_t>(bits % n);
    }

private:
    std::uint64_t next() {
        std::uint64_t z = (state_ += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    std::uint64_t state_;
};

Interval confidence_interval(Samples& estimates) {
    std::sort(estimates.begin(), estimates.end());
    return {percentile(estimates, 0.025), percentile(estimates, 0.975)};
}

void bootstrap(SampleView sorted, BootstrapOptions options, SampleStats& stats) {
    if (options.resamples == 0) throw std::invalid_argument("resamples must be positive");
    if (sorted.front() == sorted.back()) {
        stats.mean_ci = stats.median_ci = {sorted.front(), sorted.front()};
        return;
    }

    SplitMix64 rng(options.seed);
    Samples draw(sorted.size()), means(options.resamples), medians(options.resamples);
    for (std::size_t b = 0; b < options.resamples; ++b) {
        for (double& value : draw) value = sorted[rng.index(sorted.size())];
        means[b] = average(draw);
        medians[b] = select_median(draw);
    }
    stats.mean_ci = confidence_interval(means);
    stats.median_ci = confidence_interval(medians);
}

// Select from the implicit matrix y[j] - x[i]. Each row is sorted, and its
// upper_bound moves only to the right as i increases. Snap both search bounds
// to observed differences so the result is exact even across gaps and ties.
double select_shift(SampleView x, SampleView y, std::size_t rank) {
    double lo = y.front() - x.back();
    double hi = y.back() - x.front();
    if (!std::isfinite(lo) || !std::isfinite(hi)) {
        throw std::overflow_error("pairwise difference exceeds double range");
    }
    while (lo < hi) {
        double pivot = std::midpoint(lo, hi);
        if (pivot == hi) pivot = lo;
        std::size_t j = 0, count = 0;
        double below = lo, above = hi;
        for (double a : x) {
            while (j < y.size() && y[j] - a <= pivot) ++j;
            count += j;
            if (j > 0) below = std::max(below, y[j - 1] - a);
            if (j < y.size()) above = std::min(above, y[j] - a);
        }
        if (rank < count) hi = below;
        else lo = above;
    }
    return lo;
}

double hodges_lehmann(SampleView x, SampleView y) {
    if (x.size() > std::numeric_limits<std::size_t>::max() / y.size()) {
        throw std::overflow_error("too many sample pairs");
    }
    const auto pairs = x.size() * y.size();
    const double right = select_shift(x, y, pairs / 2);
    if (pairs % 2 != 0) return right;
    return std::midpoint(select_shift(x, y, pairs / 2 - 1), right);
}

// Midranks are doubled to give integral indices. Each observation, including
// each member of a tie, is a separate choice in the permutation distribution.
double permutation_p(const std::vector<std::size_t>& ranks, std::size_t n,
                     std::size_t observed) {
    const auto max_sum = ranks.size() * (ranks.size() + 1);
    std::vector<std::vector<std::uint64_t>> ways(n + 1, std::vector<std::uint64_t>(max_sum + 1));
    ways[0][0] = 1;
    std::size_t seen = 0;
    for (auto rank : ranks) {
        ++seen;
        for (auto k = std::min(n, seen); k > 0; --k) {
            for (auto sum = rank; sum <= max_sum; ++sum) {
                ways[k][sum] += ways[k - 1][sum - rank];
            }
        }
    }
    const auto center = n * (ranks.size() + 1);
    const auto distance = [center](std::size_t sum) {
        return sum < center ? center - sum : sum - center;
    };
    std::uint64_t extreme = 0, total = 0;
    for (std::size_t sum = 0; sum <= max_sum; ++sum) {
        total += ways[n][sum];
        if (distance(sum) >= distance(observed)) extreme += ways[n][sum];
    }
    return static_cast<double>(extreme) / static_cast<double>(total);
}

} // namespace

double quantile(SampleView samples, double p) {
    if (!(p >= 0 && p <= 1)) throw std::invalid_argument("quantile must be in [0, 1]");
    return percentile(sorted_copy(samples), p);
}

SampleStats summarize(SampleView samples, BootstrapOptions options) {
    const auto sorted = sorted_copy(samples);
    SampleStats stats{};
    stats.count = sorted.size();
    stats.min = sorted.front();
    stats.max = sorted.back();
    stats.mean = average(sorted);
    if (stats.count > 1 && stats.min != stats.max) {
        const double scale = std::max(stats.max - stats.mean, stats.mean - stats.min);
        double squares = 0, residual = 0;
        for (double x : sorted) {
            const double d = (x - stats.mean) / scale;
            squares += d * d;
            residual += d;
        }
        // The true mean can lie between adjacent representable doubles.
        const double n = static_cast<double>(stats.count);
        const double corrected = squares - residual * residual / n;
        stats.stddev = scale * std::sqrt(std::max(0.0, corrected) / (n - 1));
    }
    stats.cv_percent = stats.mean == 0 ? 0 : 100 * (stats.stddev / std::abs(stats.mean));
    stats.median = percentile(sorted, 0.5);
    stats.p90 = percentile(sorted, 0.9);
    stats.p95 = percentile(sorted, 0.95);
    stats.p99 = percentile(sorted, 0.99);
    stats.iqr = percentile(sorted, 0.75) - percentile(sorted, 0.25);
    stats.mad = median_deviation(sorted, stats.median);
    bootstrap(sorted, options, stats);
    return stats;
}

Samples filter_samples(SampleView samples, FilterOptions options) {
    check_samples(samples);
    Samples kept(samples.begin(), samples.end());
    if (options.mode == FilterMode::percentile || options.mode == FilterMode::percentile_and_mad) {
        if (!(options.lower >= 0 && options.lower < options.upper && options.upper <= 1)) {
            throw std::invalid_argument("expected 0 <= lower < upper <= 1");
        }
        const auto sorted = sorted_copy(kept);
        const double low = percentile(sorted, options.lower);
        const double high = percentile(sorted, options.upper);
        std::erase_if(kept, [=](double x) { return x < low || x > high; });
        if (kept.empty()) throw std::invalid_argument("percentile filter removed every sample");
    }
    if (options.mode == FilterMode::mad || options.mode == FilterMode::percentile_and_mad) {
        if (!(options.mad_multiplier > 0 && std::isfinite(options.mad_multiplier))) {
            throw std::invalid_argument("MAD multiplier must be finite and positive");
        }
        const double center = quantile(kept, 0.5);
        const double limit = options.mad_multiplier * 1.4826 * median_deviation(kept, center);
        std::erase_if(kept, [=](double x) { return std::abs(x - center) > limit; });
        if (kept.empty()) throw std::invalid_argument("MAD filter removed every sample");
    }
    return kept;
}

MannWhitneyResult mann_whitney_u(SampleView baseline, SampleView candidate) {
    const auto x = sorted_copy(baseline);
    const auto y = sorted_copy(candidate);
    const bool exact = x.size() + y.size() <= 32;
    std::vector<std::size_t> ranks;
    std::size_t i = 0, j = 0;
    double twice_rank_sum = 0;
    double tie_sum = 0;
    while (i < x.size() || j < y.size()) {
        const double value = (j == y.size() || (i < x.size() && x[i] < y[j])) ? x[i] : y[j];
        const auto first = i + j;
        const auto start_x = i;
        while (i < x.size() && x[i] == value) ++i;
        while (j < y.size() && y[j] == value) ++j;
        const auto twice_rank = (first + 1) + (i + j);
        const auto tied = i + j - first;
        twice_rank_sum += static_cast<double>(i - start_x) * static_cast<double>(twice_rank);
        const auto t = static_cast<double>(tied);
        tie_sum += t * (t - 1) * (t + 1);
        if (exact) ranks.insert(ranks.end(), tied, twice_rank);
    }

    const auto n = static_cast<double>(x.size());
    const auto m = static_cast<double>(y.size());
    const double total = n + m;
    const double u = (twice_rank_sum - n * (n + 1)) / 2;
    const double variance = (n * m / 12) * (total + 1 - tie_sum / (total * (total - 1)));
    const double offset = u - n * m / 2;
    const double corrected = std::copysign(std::max(0.0, std::abs(offset) - 0.5), offset);
    const double z = variance > 0 ? corrected / std::sqrt(variance) : 0;
    MannWhitneyResult result{u, z, std::erfc(std::abs(z) / std::sqrt(2.0)),
                             hodges_lehmann(x, y), std::nullopt};
    if (exact) result.exact_p_value = permutation_p(ranks, x.size(), static_cast<std::size_t>(twice_rank_sum));
    return result;
}

} // namespace bench_stat
