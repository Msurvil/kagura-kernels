#pragma once

#include "entropy_probe/routing.hpp"

#include <optional>

namespace entropy_probe {

struct Thresholds {
    double dead_epsilon = 1e-6;
    double collapse_threshold = 0.9;
};

struct ZipfFit {
    double alpha;
    // Constant positive frequencies have zero variance.
    std::optional<double> r_squared;
};

struct LayerStats {
    Count total;
    double entropy; // nats
    double normalized_entropy;
    double effective_experts;
    double normalized_perplexity;
    double gini;
    double cv;
    double top1_share;
    double top10pct_share;
    std::size_t dead_count;
    bool collapsed;
    std::optional<ZipfFit> zipf;
};

// Reuse one analyzer per concurrent reader. Its scratch space is allocated once.
class Analyzer {
public:
    explicit Analyzer(std::size_t experts, Thresholds thresholds = {});

    // No samples means no statistics or alerts.
    [[nodiscard]] std::optional<LayerStats> analyze(const Probe& probe, std::size_t layer,
                                                    Phase phase = Phase::all);
    // Expert indices in ascending order, valid until the next analysis.
    [[nodiscard]] std::span<const std::size_t> dead_experts() const noexcept {
        return {dead_ids_.data(), dead_ids_.empty() ? 0 : dead_count_};
    }

private:
    Thresholds thresholds_;
    std::vector<Count> ranked_;
    std::vector<std::size_t> dead_ids_;
    std::size_t dead_count_ = 0;
};

struct Shift {
    double kl_divergence; // KL(before || after), nats
    double total_variation;
};

// Returns no value when either sample is empty. Match bins by expert ID.
[[nodiscard]] std::optional<Shift> compare(const Probe& before, const Probe& after,
                                           std::size_t layer, Phase phase = Phase::all);

} // namespace entropy_probe
