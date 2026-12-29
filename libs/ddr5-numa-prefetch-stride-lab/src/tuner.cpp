#include "ddr5/tuner.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace ddr5 {
namespace {

void validate_set(WorkingSet set) {
    if (set.tier < Tier::L1 || set.tier > Tier::DRAM ||
        set.bytes == 0 || set.bytes % line_bytes != 0 ||
        set.bytes / line_bytes > std::numeric_limits<Word>::max())
        throw std::invalid_argument("invalid working set");
}

void validate_pattern(Pattern p) {
    if (p < Pattern::stream || p > Pattern::indirect)
        throw std::invalid_argument("unknown pattern");
}

bool faster(const Measurement& a, const Measurement& b) {
    auto key = [](const Measurement& m) {
        return std::tuple{m.ns_per_line, m.choice.distance_lines, m.choice.hint};
    };
    return key(a) < key(b);
}

double median(std::vector<double>& samples) {
    std::sort(samples.begin(), samples.end());
    return std::midpoint(samples[(samples.size() - 1) / 2], samples[samples.size() / 2]);
}

} // namespace

Prediction estimate(const CacheModel& c, std::size_t row_bytes, std::size_t working_set_bytes) {
    if (!c.l2_bytes || c.l3_bytes < c.l2_bytes || !row_bytes || !working_set_bytes ||
        !(c.dram_latency_ns > 0) || !(c.dram_bw_gbps > 0))
        throw std::invalid_argument("invalid cache model or dimensions");
    const double mlp = c.dram_latency_ns * c.dram_bw_gbps / line_bytes;
    if (!std::isfinite(mlp) || mlp <= 0) throw std::invalid_argument("invalid bandwidth-delay product");

    // Bound useful overlap by the shorter of a row and the working set.
    const auto limit = std::min(row_bytes, working_set_bytes) / line_bytes;
    if (working_set_bytes <= std::min<std::size_t>(32 * 1024, c.l2_bytes) || limit < 2)
        return {mlp, {}};
    const bool l2 = working_set_bytes <= c.l2_bytes;
    const bool l3 = working_set_bytes <= c.l3_bytes;
    const auto hint = l2 ? Hint::T0 : (l3 ? Hint::T1 : Hint::NTA);
    const double target = mlp * (l2 ? 0.25 : (l3 ? 0.5 : 1.0));
    std::size_t distance = 0;
    for (auto d : default_distances) {
        if (d > limit) break;
        distance = d;
        if (static_cast<double>(d) >= target) break;
    }
    return {mlp, {hint, distance}};
}

PrefetchAutotuner::PrefetchAutotuner(PrefetchSweepConfig config) : config_(std::move(config)) {
    const auto& c = config_;
    if (c.hints.empty() || c.distances.empty() || c.patterns.empty() || c.working_sets.empty() ||
        !c.samples || !c.min_sample_bytes || c.row_bytes % line_bytes != 0)
        throw std::invalid_argument("empty sweep or misaligned row");
    for (auto h : c.hints)
        if (h < Hint::T0 || h > Hint::NONE) throw std::invalid_argument("unknown hint");
    for (auto p : c.patterns) validate_pattern(p);
    for (auto set : c.working_sets) {
        validate_set(set);
        estimate(c.cache, c.row_bytes, set.bytes);
    }
}

SweepResult PrefetchAutotuner::tune(Pattern pattern, WorkingSet set,
                                    const std::function<double(Prefetch)>& measure) const {
    validate_set(set);
    validate_pattern(pattern);
    const auto prediction = estimate(config_.cache, config_.row_bytes, set.bytes);
    SweepResult result{pattern, set, prediction, {}, {}, std::nullopt};
    const auto lines = set.bytes / line_bytes;
    const auto width = pattern == Pattern::columns ? config_.row_bytes / line_bytes : 1;
    const auto visits = 1 + (lines - 1) / width;
    const auto normalize = [visits](Prefetch p) {
        return p.distance_lines < visits ? p.effective() : Prefetch{};
    };
    const auto initial = normalize(prediction.initial);
    std::vector<Prefetch> candidates;
    std::vector<std::size_t> mapping;
    for (auto h : config_.hints) {
        for (auto d : config_.distances) {
            const Prefetch choice{h, d};
            result.measurements.push_back({choice, 0});
            const auto effective = normalize(choice);
            const auto it = std::find(candidates.begin(), candidates.end(), effective);
            mapping.push_back(static_cast<std::size_t>(it - candidates.begin()));
            if (it == candidates.end()) candidates.push_back(effective);
        }
    }

    // Start with the prediction when available, then rotate the order each round.
    std::vector<std::vector<double>> times(candidates.size(), std::vector<double>(config_.samples));
    const auto first = std::find(candidates.begin(), candidates.end(), initial);
    auto start = static_cast<std::size_t>(first - candidates.begin()) % candidates.size();
    for (std::size_t sample = 0; sample < config_.samples; ++sample) {
        for (std::size_t j = 0; j < candidates.size(); ++j) {
            const auto i = (start + j) % candidates.size();
            const double time = measure(candidates[i]);
            if (!(time > 0) || !std::isfinite(time)) throw std::domain_error("invalid timing");
            times[i][sample] = time;
        }
        start = (start + 1) % candidates.size();
    }

    std::vector<double> medians;
    for (std::size_t i = 0; i < candidates.size(); ++i) {
        const Measurement m{candidates[i], median(times[i])};
        medians.push_back(m.ns_per_line);
        if (i == 0 || faster(m, result.best)) result.best = m;
        if (m.choice == initial) result.predicted_ns_per_line = m.ns_per_line;
    }
    for (std::size_t i = 0; i < mapping.size(); ++i)
        result.measurements[i].ns_per_line = medians[mapping[i]];
    return result;
}

} // namespace ddr5
