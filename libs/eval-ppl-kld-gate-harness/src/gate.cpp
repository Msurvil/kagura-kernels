#include "gate_internal.hpp"
#include "internal.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>
#include <utility>

namespace ppl_gate {
namespace {

void validate_rule(Rule rule) {
    if (rule.metric < Metric::mean_kl || rule.metric > Metric::top5_flip_rate ||
        !std::isfinite(rule.warn_above) || !std::isfinite(rule.fail_above) ||
        rule.warn_above > rule.fail_above)
        throw std::invalid_argument("Invalid metric or threshold order");
}

double percentage(double nll_change) {
    const double pct = 100.0 * std::expm1(nll_change);
    if (!std::isfinite(pct)) throw std::overflow_error("PPL change exceeds FP64 range");
    return pct;
}

struct Totals {
    detail::Sum ref;
    detail::Sum cand;
    double full = 0;
    double top64 = 0;
    double jsd = 0;
    double flip1 = 0;
    double overlap = 0;
    double flip5 = 0;

    void add(const SampleMetrics& sample) {
        ref.add(sample.reference_nll);
        cand.add(sample.candidate_nll);
        full += sample.full_kl;
        top64 += sample.top64_kl;
        jsd += sample.jsd;
        flip1 += sample.top1_flip;
        overlap += sample.top5_overlap;
        flip5 += sample.top5_flip;
    }
};

Distribution distribution(std::vector<double>& values, double sum) {
    std::sort(values.begin(), values.end());
    const auto n = values.size();
    return {sum / n, values[n - 1 - n / 20], values.back()};
}

Summary summarize(std::span<const SampleMetrics> samples) {
    const auto n = samples.size();
    std::vector<double> full(n), top64(n);
    Totals totals;
    for (std::size_t i = 0; i < n; ++i) {
        totals.add(samples[i]);
        full[i] = samples[i].full_kl;
        top64[i] = samples[i].top64_kl;
    }
    const double rn = totals.ref.value / n;
    const double cn = totals.cand.value / n;
    const double rp = std::exp(rn);
    const double cp = std::exp(cn);
    return {n, rn, cn, rp, cp, cp - rp,
            percentage(cn - rn), distribution(full, totals.full), distribution(top64, totals.top64),
            totals.jsd / n, totals.flip1 / n, totals.overlap / n, totals.flip5 / n};
}

struct Stratum {
    std::string name;
    std::vector<std::size_t> prompts;
};

std::vector<Stratum> stratify(const Suite& suite) {
    std::vector<Stratum> strata;
    for (std::size_t id = 0; id < suite.prompts.size(); ++id) {
        const auto& key = suite.prompts[id].category;
        auto it = std::find_if(strata.begin(), strata.end(), [&](const Stratum& s) {
            return s.name == key;
        });
        if (it == strata.end())
            strata.push_back({key, {id}});
        else
            it->prompts.push_back(id);
    }
    return strata;
}

std::size_t draw(std::mt19937_64& generator, std::size_t count) {
    // Explicit rejection mapping keeps the stream identical across standard libraries.
    constexpr auto maximum = std::mt19937_64::max();
    const auto limit = maximum - maximum % count;
    std::uint64_t x;
    do {
        x = generator();
    } while (x >= limit);
    return static_cast<std::size_t>(x % count);
}

Interval bounds(std::vector<double>& values) {
    std::sort(values.begin(), values.end());
    // Nearest-rank 2.5th and 97.5th percentiles
    return {values[(values.size() - 1) / 40], values[values.size() - 1 - values.size() / 40]};
}

ConfidenceIntervals bootstrap(std::span<const SampleMetrics> samples, std::size_t stages,
                              const std::vector<Stratum>& strata, const GateConfig& config) {
    std::mt19937_64 generator(config.seed);
    const auto n = samples.size();
    const auto b = config.bootstrap_replicates;
    std::vector<double> kl(b), pct(b), jsd(b), flip1(b), flip5(b);
    for (std::size_t iteration = 0; iteration < b; ++iteration) {
        Totals totals;
        for (const auto& stratum : strata) {
            const auto count = stratum.prompts.size();
            for (std::size_t j = 0; j < count; ++j) {
                const auto prompt = stratum.prompts[draw(generator, count)];
                for (const auto& sample : samples.subspan(prompt * stages, stages))
                    totals.add(sample);
            }
        }
        kl[iteration] = (config.kl_mode == KlMode::full ? totals.full : totals.top64) / n;
        pct[iteration] = percentage(totals.cand.value / n - totals.ref.value / n);
        jsd[iteration] = totals.jsd / n;
        flip1[iteration] = totals.flip1 / n;
        flip5[iteration] = totals.flip5 / n;
    }
    return {bounds(kl), bounds(pct), bounds(jsd), bounds(flip1), bounds(flip5)};
}

}  // namespace

void detail::validate_suite(const Suite& suite) {
    if (suite.prompts.empty() || suite.stages.empty() ||
        suite.prompts.size() > std::numeric_limits<std::size_t>::max() / suite.stages.size())
        throw std::invalid_argument("Invalid suite dimensions");
    for (auto it = suite.prompts.begin(); it != suite.prompts.end(); ++it) {
        if (it->category.empty() || it->name.empty() ||
            std::find(suite.prompts.begin(), it, *it) != it)
            throw std::invalid_argument("Expected unique, named prompts within each category");
    }
    for (auto it = suite.stages.begin(); it != suite.stages.end(); ++it) {
        if (it->empty() || std::find(suite.stages.begin(), it, *it) != it)
            throw std::invalid_argument("Expected unique, named stages");
    }
}

Check detail::assess(Rule rule, const Summary& summary, KlMode mode) {
    validate_rule(rule);
    const auto kl = mode == KlMode::full ? summary.full_kl : summary.top64_kl;
    double value;
    switch (rule.metric) {
        case Metric::mean_kl: value = kl.mean; break;
        case Metric::p95_kl: value = kl.p95; break;
        case Metric::max_kl: value = kl.maximum; break;
        case Metric::ppl_delta_pct: value = summary.ppl_delta_pct; break;
        case Metric::mean_jsd: value = summary.mean_jsd; break;
        case Metric::top1_flip_rate: value = summary.top1_flip_rate; break;
        case Metric::top5_flip_rate: value = summary.top5_flip_rate; break;
        default: throw std::invalid_argument("Unknown metric");
    }
    const auto verdict = value > rule.fail_above ? Verdict::fail :
                         value > rule.warn_above ? Verdict::warn : Verdict::pass;
    return {rule, value, verdict};
}

QuantRegressionGate::QuantRegressionGate(Suite suite, GateConfig config, Backend backend)
    : suite_(std::move(suite)), config_(std::move(config)), backend_(backend) {
    detail::validate_suite(suite_);
    if ((config_.kl_mode != KlMode::full && config_.kl_mode != KlMode::top64) ||
        config_.rules.empty() || config_.bootstrap_replicates == 0)
        throw std::invalid_argument("Invalid gate configuration");
    for (const auto& rule : config_.rules) validate_rule(rule);
    tokens_.resize(suite_.prompts.size() * suite_.stages.size());
    samples_.resize(tokens_.size());
}

SampleMetrics QuantRegressionGate::observe(std::size_t prompt, std::size_t stage,
                                          std::span<const float> reference,
                                          std::span<const float> candidate, std::size_t target) {
    if (prompt >= suite_.prompts.size() || stage >= suite_.stages.size())
        throw std::out_of_range("Unknown prompt or stage");
    const auto slot = prompt * suite_.stages.size() + stage;
    if (tokens_[slot].vocabulary) throw std::logic_error("Duplicate sample");
    samples_[slot] = evaluate(reference, candidate, target, backend_);
    tokens_[slot] = {reference.size(), target};
    return samples_[slot];
}

Report QuantRegressionGate::finish(std::string candidate) const {
    if (candidate.empty()) throw std::invalid_argument("Missing candidate name");
    for (const auto& token : tokens_)
        if (!token.vocabulary) throw std::logic_error("Incomplete suite");

    Report report{};
    report.candidate = std::move(candidate);
    report.suite = suite_;
    report.tokens = tokens_;
    report.kl_mode = config_.kl_mode;
    report.bootstrap_replicates = config_.bootstrap_replicates;
    report.seed = config_.seed;
    report.overall = summarize(samples_);
    const auto strata = stratify(suite_);
    const auto stages = suite_.stages.size();
    std::vector<SampleMetrics> group;
    group.reserve(samples_.size());
    for (const auto& stratum : strata) {
        group.clear();
        for (const auto prompt : stratum.prompts) {
            const auto begin = samples_.begin() + prompt * stages;
            group.insert(group.end(), begin, begin + stages);
        }
        report.categories.push_back({stratum.name, summarize(group)});
    }
    for (std::size_t stage = 0; stage < stages; ++stage) {
        group.clear();
        for (std::size_t i = stage; i < samples_.size(); i += stages) group.push_back(samples_[i]);
        report.stages.push_back({suite_.stages[stage], summarize(group)});
    }
    report.ci95 = bootstrap(samples_, stages, strata, config_);
    report.verdict = Verdict::pass;
    for (const auto& rule : config_.rules) {
        report.checks.push_back(detail::assess(rule, report.overall, config_.kl_mode));
        report.verdict = std::max(report.verdict, report.checks.back().verdict);
    }
    return report;
}

}  // namespace ppl_gate
