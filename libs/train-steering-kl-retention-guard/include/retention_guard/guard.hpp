#pragma once

#include <cstddef>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace retention_guard {

enum class Backend { automatic, scalar, avx2_fma };
[[nodiscard]] bool avx2_fma_available() noexcept;

struct Label {
    std::size_t truth;
    std::size_t target;
};

// Each row represents logits(alpha) = base_logits + alpha * direction.
struct Domain {
    std::string name;
    std::size_t vocabulary;
    std::vector<float> base_logits;
    std::vector<float> direction;
    std::vector<Label> labels;
};

struct SampleScore {
    double kl;
    double jsd;
    double top1_preserve;
    double top5_overlap;
    double log_perplexity_ratio;
    double target_shift;
};

struct Metrics {
    double kl;
    double jsd;
    double top1_preserve;
    double top5_overlap;
    double perplexity_ratio;
    double target_shift;

    [[nodiscard]] double top1_flip_rate() const noexcept { return 1 - top1_preserve; }
    [[nodiscard]] double top5_flip_rate() const noexcept { return 1 - top5_overlap; }
};

struct Summary {
    Metrics worst;  // Independent extrema across domains.
    double target_shift;  // Mean over all samples.
};

struct DomainResult {
    std::string name;
    std::size_t samples;
    Metrics metrics;
};

struct Evaluation {
    double alpha;
    Summary summary;
    std::vector<DomainResult> domains;
};

// Owns the input and prepared baseline. Concurrent reads use no shared scratch.
class ProbeSuite {
public:
    explicit ProbeSuite(std::vector<Domain> domains);
    [[nodiscard]] std::size_t domain_count() const noexcept;
    [[nodiscard]] std::size_t sample_count(std::size_t domain) const;

    // Both span-based APIs require exactly one output per sample or domain.
    void score_batch(std::size_t domain, double alpha, std::span<SampleScore> output,
                     Backend backend = Backend::automatic) const;
    [[nodiscard]] Summary evaluate_into(double alpha, std::span<Metrics> output,
                                        Backend backend = Backend::automatic) const;
    [[nodiscard]] Evaluation evaluate(double alpha, Backend backend = Backend::automatic) const;
    [[nodiscard]] std::vector<Evaluation> sweep(std::span<const double> scales,
                                                Backend backend = Backend::automatic) const;

private:
    struct Data;
    std::shared_ptr<const Data> data_;
    friend class SafeScaleFinder;
};

struct Bounds {
    double kl_cap;
    double top1_floor;
    double min_target_shift;
};

struct Decision {
    bool retention_ok;
    bool target_ok;
    [[nodiscard]] bool accepted() const noexcept { return retention_ok && target_ok; }
};

[[nodiscard]] Decision check(const Summary& summary, Bounds bounds);

struct SearchOptions {
    double alpha_max;
    double tolerance = 1e-6;  // Absolute scale bracket width.
    std::size_t max_iterations = 80;
};

enum class SearchStatus { accepted, infeasible, iteration_limit };

struct SearchResult {
    SearchStatus status;
    double applied_alpha;  // Always zero on rollback.
    double upper_bound;
    std::size_t iterations;
    Evaluation candidate;  // Scalar audit of the best sampled candidate.
    Bounds bounds;
    [[nodiscard]] bool accepted() const noexcept { return status == SearchStatus::accepted; }
};

class SafeScaleFinder {
public:
    explicit SafeScaleFinder(Bounds bounds);
    [[nodiscard]] SearchResult find(const ProbeSuite& suite, SearchOptions options) const;
private:
    Bounds bounds_;
};

}  // namespace retention_guard
