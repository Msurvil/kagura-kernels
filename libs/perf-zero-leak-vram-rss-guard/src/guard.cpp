#include "leak_guard/guard.hpp"

#include <cmath>
#include <compare>
#include <limits>

namespace leak_guard {
namespace {

// A weighted sum has at most 2^32 terms, each a 64-bit counter times
// a 32-bit weight. Two words suffice even when the baseline is near 2^64.
struct WeightedSum {
    std::uint64_t high{};
    std::uint64_t low{};

    auto operator<=>(const WeightedSum&) const = default;

    void add(std::uint64_t value, std::uint32_t weight) noexcept {
        const auto bottom = (value & 0xffffffffULL) * weight;
        const auto top = (value >> 32) * weight;
        const auto before = low;
        low += bottom;
        high += low < before;
        const auto after_bottom = low;
        low += top << 32;
        high += (top >> 32) + (low < after_bottom);
    }

    WeightedSum operator-(const WeightedSum& lesser) const noexcept {
        return {high - lesser.high - (low < lesser.low), low - lesser.low};
    }

    void twice() noexcept {
        high = (high << 1) | (low >> 63);
        low <<= 1;
    }
};

// M*(M+1)*(M+2)/6. Cancel the factors of 2 and 3 before multiplying.
WeightedSum denominator(std::uint32_t cycles) noexcept {
    const std::uint64_t m = cycles;
    const auto pair = m % 2 == 0 ? (m + 1) * ((m + 2) / 2)
                                 : ((m + 1) / 2) * (m + 2);
    WeightedSum result{};
    if (cycles % 3 == 0) {
        result.add(pair, cycles / 3);
    } else {
        result.add(pair / 3, cycles);
    }
    return result;
}

double ratio(WeightedSum n, WeightedSum d) noexcept {
    constexpr int digits = std::numeric_limits<double>::digits;
    constexpr WeightedSum exact{0, std::uint64_t{1} << digits};
    if (n == WeightedSum{}) {
        return 0;
    }
    if (n <= exact && d <= exact) {
        return static_cast<double>(n.low) / static_cast<double>(d.low);
    }

    // Rounding large operands separately can move an exact slope above its
    // limit. Normalize to [1/2, 1) and round the quotient once, ties to even.
    // Each side of the centered sum is bounded by ceil(M/2)^2 * (2^64-1),
    // leaving two spare bits for normalization and doubling the remainder.
    int exponent = 0;
    while (n < d) {
        n.twice();
        --exponent;
    }
    while (n >= d) {
        d.twice();
        ++exponent;
    }
    std::uint64_t fraction = 0;
    for (int i = 0; i < digits; ++i) {
        n.twice();
        fraction <<= 1;
        if (n >= d) {
            n = n - d;
            ++fraction;
        }
    }
    n.twice();
    if (n > d || (n == d && (fraction & 1) != 0)) {
        ++fraction;
    }
    return std::ldexp(static_cast<double>(fraction), exponent - digits);
}

struct Fit {
    WeightedSum positive{};
    WeightedSum negative{};

    void observe(std::uint64_t value, std::uint64_t index, std::uint32_t cycles) noexcept {
        if (2 * index < cycles) {
            negative.add(value, static_cast<std::uint32_t>(cycles - 2 * index));
        } else {
            positive.add(value, static_cast<std::uint32_t>(2 * index - cycles));
        }
    }

    double slope(WeightedSum divisor) const noexcept {
        return positive >= negative ? ratio(positive - negative, divisor)
                                    : -ratio(negative - positive, divisor);
    }
};

using Readings = std::array<std::optional<std::uint64_t>, metric_count>;

Readings counters(const ResourceSample& sample) noexcept {
    return {sample.rss_bytes, sample.virtual_bytes, sample.fd_count,
            sample.vram_bytes, sample.close_wait_count};
}

} // namespace

Report LeakRegressionGuard::run_impl(Sampler& sampler, void* context,
                                     bool (*cycle)(void*)) const noexcept {
    Report report{};
    report.config = config_;
    report.metrics = {{
        {config_.max_rss_slope, config_.max_rss_delta},
        {config_.max_virtual_slope, config_.max_virtual_delta},
        {config_.max_fd_slope, config_.max_fd_delta},
        {config_.max_vram_slope, config_.max_vram_leak_bytes},
        {config_.max_close_wait_slope, config_.max_close_wait_delta}
    }};
    const auto cycles = config_.measured_iterations;
    if (cycles == 0) {
        return report;
    }
    for (const auto& metric : report.metrics) {
        if (!std::isfinite(metric.max_slope) || metric.max_slope < 0) {
            return report;
        }
    }

    auto run_cycle = [&]() noexcept {
        try {
            return cycle(context);
        } catch (...) {
            return false;
        }
    };
    auto read_sample = [&]() noexcept -> std::optional<ResourceSample> {
        try {
            return sampler.sample();
        } catch (...) {
            return std::nullopt;
        }
    };

    while (report.completed_warmups < config_.warmup_iterations) {
        if (!run_cycle()) {
            report.status = Status::lifecycle_failed;
            return report;
        }
        ++report.completed_warmups;
    }

    std::array<Fit, metric_count> fits{};
    Readings baseline{};
    Readings current{};
    for (std::uint64_t i = 0; i <= cycles; ++i) {
        if (i != 0) {
            if (!run_cycle()) {
                report.status = Status::lifecycle_failed;
                return report;
            }
            ++report.completed_iterations;
        }
        const auto sample = read_sample();
        if (!sample) {
            report.status = Status::sampling_failed;
            return report;
        }
        current = counters(*sample);
        if (i == 0) {
            if ((config_.require_vram && !sample->vram_bytes) ||
                (config_.require_close_wait && !sample->close_wait_count)) {
                report.status = Status::missing_metric;
                return report;
            }
            baseline = current;
        }
        for (std::size_t j = 0; j < metric_count; ++j) {
            if (current[j].has_value() != baseline[j].has_value()) {
                report.status = Status::inconsistent_metrics;
                return report;
            }
            if (current[j]) {
                fits[j].observe(*current[j], i, cycles);
            }
        }
        ++report.samples;
    }

    // For x = 0..M the OLS numerator uses weights (2*x - M).
    // With these weights the denominator is M*(M+1)*(M+2)/6.
    const auto divisor = denominator(cycles);
    report.status = Status::passed;
    for (std::size_t j = 0; j < metric_count; ++j) {
        if (baseline[j]) {
            auto& result = report.metrics[j];
            result.available = true;
            result.start = *baseline[j];
            result.end = *current[j];
            result.slope = fits[j].slope(divisor);
            if (result.slope_exceeded() || result.delta_exceeded()) {
                report.status = Status::leaked;
            }
        }
    }
    return report;
}

} // namespace leak_guard
