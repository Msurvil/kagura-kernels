#include <mixed_kld/gate.hpp>

#include "detail.hpp"

#include <random>
#include <stdexcept>

namespace mixed_kld {
namespace {

void validate(Threshold t, bool signed_metric = false) {
    if (!(t.warn_above <= t.fail_above) || (!signed_metric && t.warn_above < 0) ||
        t.warn_above == -std::numeric_limits<double>::infinity()) {
        throw std::invalid_argument("invalid gate threshold");
    }
}

void validate_rate(Threshold t) {
    validate(t);
    for (double x : {t.warn_above, t.fail_above}) {
        if (std::isfinite(x) && x > 1) throw std::invalid_argument("flip rate exceeds one");
    }
}

Verdict judge(double value, Threshold t) {
    if (value > t.fail_above) return Verdict::fail;
    if (value > t.warn_above) return Verdict::warn;
    return Verdict::pass;
}

Verdict judge(const Statistics& stats, const Limits& limits) {
    return std::max({judge(stats.mean, limits.mean), judge(stats.p95, limits.p95),
                     judge(stats.maximum, limits.maximum)});
}

struct Moments {
    double mean = 0;
    double m2 = 0;
    double maximum = std::numeric_limits<double>::lowest();

    void add(double x, double n) {
        const double delta = x - mean;
        mean += delta / n;
        m2 += delta * (x - mean);
        maximum = std::max(maximum, x);
    }

    Statistics report(double n, std::span<const Sample> samples, std::span<double> scratch,
                      auto extract) const {
        std::transform(samples.begin(), samples.end(), scratch.begin(), extract);
        const auto end = scratch.begin() + samples.size();
        const auto rank = end - 1 - samples.size() / 20; // ceil(0.95 * size) - 1
        std::nth_element(scratch.begin(), rank, end);
        return {mean, n > 1 ? m2 / (n - 1) : 0, *rank, maximum};
    }
};

struct TeacherMoments {
    Moments forward, reverse, jsd, top5, perplexity;
    std::uint64_t flips = 0;
    double mean_nll = 0;

    void add(const Comparison& x, double nll, double n) {
        forward.add(x.forward_kl, n);
        reverse.add(x.reverse_kl, n);
        jsd.add(x.jsd, n);
        top5.add(x.top5_overlap, n);
        perplexity.add(x.perplexity_delta, n);
        flips += !x.top1_agreement;
        mean_nll += (nll - mean_nll) / n;
    }

    TeacherSummary report(double n, std::span<const Sample> samples, std::span<double> scratch,
                          Comparison Sample::* side, double candidate_nll) const {
        auto stats = [&](const Moments& moments, double Comparison::* field) {
            return moments.report(n, samples, scratch, [=](const Sample& s) {
                return (s.*side).*field;
            });
        };
        return {stats(forward, &Comparison::forward_kl), stats(reverse, &Comparison::reverse_kl),
                stats(jsd, &Comparison::jsd), stats(top5, &Comparison::top5_overlap),
                stats(perplexity, &Comparison::perplexity_delta), static_cast<double>(flips) / n,
                detail::perplexity_delta(mean_nll, candidate_nll)};
    }
};

struct RunningStats {
    std::uint64_t count = 0;
    TeacherMoments fp, mid;
    Moments baseline, gap;
    double candidate_nll = 0;
};

} // namespace

struct DualTeacherGate::Stream {
    RunningStats stats;
    std::vector<Sample> reservoir;
    std::mt19937_64 random;

    Stream(std::size_t capacity, std::uint64_t seed) : reservoir(capacity), random(seed) {}

    void add(const Sample& x) {
        const auto index = stats.count++;
        const double n = static_cast<double>(stats.count);
        stats.fp.add(x.fp, x.fp_nll, n);
        stats.mid.add(x.mid, x.mid_nll, n);
        stats.baseline.add(x.fp_mid_kl, n);
        stats.gap.add(x.retention_gap, n);
        stats.candidate_nll += (x.candidate_nll - stats.candidate_nll) / n;

        // One uniform replacement decision preserves all metrics of the same sample.
        const auto slot = index < reservoir.size()
            ? index : std::uniform_int_distribution<std::uint64_t>(0, index)(random);
        if (slot < reservoir.size()) reservoir[static_cast<std::size_t>(slot)] = x;
    }

    std::optional<Summary> report(const GateConfig& config, std::span<double> scratch) const {
        if (!stats.count) return std::nullopt;
        const double n = static_cast<double>(stats.count);
        const auto size = std::min<std::uint64_t>(stats.count, reservoir.size());
        const std::span<const Sample> pool(reservoir.data(), static_cast<std::size_t>(size));
        const auto fp = stats.fp.report(n, pool, scratch, &Sample::fp, stats.candidate_nll);
        const auto mid = stats.mid.report(n, pool, scratch, &Sample::mid, stats.candidate_nll);
        const auto baseline = stats.baseline.report(n, pool, scratch,
                                                    [](const Sample& s) { return s.fp_mid_kl; });
        const auto gap = stats.gap.report(n, pool, scratch,
                                         [](const Sample& s) { return s.retention_gap; });
        const auto verdict = std::max({judge(fp.forward_kl, config.fp_kl),
                                       judge(mid.forward_kl, config.mid_kl),
                                       judge(gap, config.retention_gap),
                                       judge(fp.flip_rate, config.fp_flip_rate),
                                       judge(mid.flip_rate, config.mid_flip_rate)});
        return Summary{stats.count, fp, mid, baseline, gap, verdict};
    }
};

DualTeacherGate::DualTeacherGate(std::size_t max_vocab, std::size_t stages, GateConfig config)
    : config_(config), evaluator_(max_vocab, config.backend) {
    if (!stages || !config.reservoir_size) {
        throw std::invalid_argument("stage count and reservoir size must be positive");
    }
    if (stages >= streams_.max_size()) throw std::length_error("too many stages");
    for (auto metric : {&Limits::mean, &Limits::p95, &Limits::maximum}) {
        validate(config.fp_kl.*metric);
        validate(config.mid_kl.*metric);
        validate(config.retention_gap.*metric, true);
    }
    validate_rate(config.fp_flip_rate);
    validate_rate(config.mid_flip_rate);
    scratch_.resize(config.reservoir_size);
    streams_.reserve(stages + 1);
    for (std::size_t i = 0; i <= stages; ++i) {
        streams_.emplace_back(config.reservoir_size, config.seed + i);
    }
}

DualTeacherGate::~DualTeacherGate() = default;

Decision DualTeacherGate::observe(std::size_t stage, Logits fp, Logits mid, Logits candidate,
                                  std::size_t target_token) {
    if (stage >= streams_.size() - 1) throw std::out_of_range("invalid stage");
    if (streams_.back().stats.count == std::numeric_limits<std::uint64_t>::max()) {
        throw std::overflow_error("sample counter exhausted");
    }
    const auto x = evaluator_.evaluate(fp, mid, candidate, target_token);
    const auto verdict = std::max({judge(x.fp.forward_kl, config_.fp_kl.maximum),
                                   judge(x.mid.forward_kl, config_.mid_kl.maximum),
                                   judge(x.retention_gap, config_.retention_gap.maximum)});
    streams_[stage].add(x);
    streams_.back().add(x);
    return {x, verdict};
}

std::optional<Summary> DualTeacherGate::stage_summary(std::size_t stage) const {
    if (stage >= streams_.size() - 1) throw std::out_of_range("invalid stage");
    return streams_[stage].report(config_, scratch_);
}

std::optional<Summary> DualTeacherGate::summary() const {
    return streams_.back().report(config_, scratch_);
}

void DualTeacherGate::reset() {
    for (std::size_t i = 0; i < streams_.size(); ++i) {
        streams_[i].stats = {};
        streams_[i].random.seed(config_.seed + i);
    }
}

} // namespace mixed_kld
