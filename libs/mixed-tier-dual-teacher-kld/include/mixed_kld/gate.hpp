#pragma once

#include <mixed_kld/divergence.hpp>

#include <cstdint>
#include <limits>
#include <optional>

namespace mixed_kld {

enum class Verdict { pass, warn, fail };

// Equality stays in the lower severity band. Default construction disables a limit.
struct Threshold {
    double warn_above = std::numeric_limits<double>::infinity();
    double fail_above = std::numeric_limits<double>::infinity();
};

struct Limits {
    Threshold mean;
    Threshold p95;
    Threshold maximum;
};

struct GateConfig {
    Backend backend = Backend::automatic;
    std::size_t reservoir_size = 1024;
    std::uint64_t seed = 42;
    Limits fp_kl{{0.02, 0.05}, {0.05, 0.10}, {0.10, 0.25}};
    Limits mid_kl{{0.02, 0.05}, {0.05, 0.10}, {0.10, 0.25}};
    Limits retention_gap{{0.005, 0.02}, {0.01, 0.05}, {0.05, 0.10}};
    Threshold fp_flip_rate{0.05, 0.10};
    Threshold mid_flip_rate{0.05, 0.10};
};

struct Statistics {
    double mean;
    double variance; // sample variance, zero for one observation
    double p95;      // nearest rank on the reservoir
    double maximum;
};

struct TeacherSummary {
    Statistics forward_kl;
    Statistics reverse_kl;
    Statistics jsd;
    Statistics top5_overlap;
    Statistics perplexity_delta;
    double flip_rate;
    double corpus_perplexity_delta;
};

struct Summary {
    std::uint64_t count;
    TeacherSummary fp;
    TeacherSummary mid;
    Statistics fp_mid_kl;
    Statistics retention_gap;
    Verdict verdict;
};

struct Decision {
    Sample metrics;
    Verdict verdict;
};

class DualTeacherGate {
public:
    DualTeacherGate(std::size_t max_vocab, std::size_t stages, GateConfig config = {});
    ~DualTeacherGate();
    DualTeacherGate(const DualTeacherGate&) = delete;
    DualTeacherGate& operator=(const DualTeacherGate&) = delete;

    [[nodiscard]] Backend backend() const noexcept { return evaluator_.backend(); }
    // A sample is judged against the three maximum limits. Aggregates also
    // apply mean, p95 and flip rate limits. Invalid inputs leave all counts intact.
    Decision observe(std::size_t stage, Logits fp, Logits mid, Logits candidate,
                     std::size_t target_token);
    [[nodiscard]] std::optional<Summary> stage_summary(std::size_t stage) const;
    [[nodiscard]] std::optional<Summary> summary() const;
    void reset();

private:
    struct Stream;
    GateConfig config_;
    Evaluator evaluator_;
    std::vector<Stream> streams_; // one per stage, then the pooled stream
    mutable std::vector<double> scratch_;
};

} // namespace mixed_kld
