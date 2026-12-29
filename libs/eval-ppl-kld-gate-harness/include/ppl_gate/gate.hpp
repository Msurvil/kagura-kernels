#pragma once

#include "ppl_gate/metrics.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace ppl_gate {

struct Prompt {
    std::string category;
    std::string name;
    bool operator==(const Prompt&) const = default;
};

struct Suite {
    std::vector<Prompt> prompts;
    std::vector<std::string> stages;
    bool operator==(const Suite&) const = default;
};

enum class KlMode { full, top64 };
enum class Metric { mean_kl, p95_kl, max_kl, ppl_delta_pct, mean_jsd, top1_flip_rate, top5_flip_rate };
enum class Verdict { pass, warn, fail };

struct Rule {
    Metric metric;
    double warn_above;
    double fail_above;
};

struct GateConfig {
    KlMode kl_mode = KlMode::full;
    std::vector<Rule> rules = {{Metric::mean_kl, 0.04, 0.05}, {Metric::ppl_delta_pct, 1.0, 1.5}};
    std::size_t bootstrap_replicates = 2000;
    std::uint64_t seed = 42;
};

struct Distribution {
    double mean;
    double p95;
    double maximum;
};

struct Summary {
    std::size_t count;
    double reference_nll;
    double candidate_nll;
    double reference_ppl;
    double candidate_ppl;
    double delta_ppl;
    double ppl_delta_pct;
    Distribution full_kl;
    Distribution top64_kl;
    double mean_jsd;
    double top1_flip_rate;
    double top5_overlap;
    double top5_flip_rate;
};

struct Group {
    std::string name;
    Summary summary;
};

struct Interval {
    double lower;
    double upper;
};

struct ConfidenceIntervals {
    Interval mean_kl;  // Selected KL mode
    Interval ppl_delta_pct;
    Interval mean_jsd;
    Interval top1_flip_rate;
    Interval top5_flip_rate;
};

struct Check {
    Rule rule;
    double observed;
    Verdict verdict;
};

struct Token {
    std::size_t vocabulary;
    std::size_t target;
    bool operator==(const Token&) const = default;
};

struct Report {
    std::string candidate;
    Suite suite;
    std::vector<Token> tokens;  // Prompt-major, then stage
    KlMode kl_mode;
    std::size_t bootstrap_replicates;
    std::uint64_t seed;
    Summary overall;
    std::vector<Group> categories;
    std::vector<Group> stages;
    ConfidenceIntervals ci95;
    std::vector<Check> checks;
    Verdict verdict;
};

class QuantRegressionGate {
public:
    explicit QuantRegressionGate(Suite suite, GateConfig config = {},
                                 Backend backend = Backend::automatic);

    // Each (prompt, stage) slot can be filled once, in any order.
    SampleMetrics observe(std::size_t prompt, std::size_t stage,
                          std::span<const float> reference, std::span<const float> candidate,
                          std::size_t target);
    [[nodiscard]] Report finish(std::string candidate) const;

private:
    Suite suite_;
    GateConfig config_;
    Backend backend_;
    std::vector<Token> tokens_;
    std::vector<SampleMetrics> samples_;
};

}  // namespace ppl_gate
