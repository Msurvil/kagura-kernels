#include "detail.hpp"

#include <numbers>
#include <utility>

namespace retention_guard {
namespace {

using detail::Sum;
using Ranking = std::array<std::size_t, 5>;

// Visit tokens in index order. Equal scores never displace an earlier token.
// Comparing differences keeps shared logit and direction offsets out of the sum.
Ranking rank(const float* logits, const float* direction, std::size_t size, double alpha,
             std::size_t k) {
    Ranking top{};
    const auto beats = [&](std::size_t i, std::size_t j) {
        return (double(logits[i]) - logits[j]) + alpha * (double(direction[i]) - direction[j]) > 0;
    };
    for (std::size_t i = 1; i < size; ++i) {
        if (i >= k && !beats(i, top[k - 1])) continue;
        auto pos = std::min(i, k - 1);
        while (pos && beats(i, top[pos - 1])) {
            top[pos] = top[pos - 1];
            --pos;
        }
        top[pos] = i;
    }
    return top;
}

void validate_domain(const Domain& d) {
    if (d.name.empty() || d.vocabulary == 0 || d.labels.empty() ||
        d.base_logits.size() != d.direction.size() ||
        d.base_logits.size() % d.vocabulary != 0 ||
        d.base_logits.size() / d.vocabulary != d.labels.size())
        throw std::invalid_argument("empty or inconsistent domain");
    for (const auto label : d.labels) {
        if (label.truth >= d.vocabulary || label.target >= d.vocabulary)
            throw std::invalid_argument("token index outside vocabulary");
    }
    for (std::size_t i = 0; i < d.base_logits.size(); ++i) {
        if (!std::isfinite(d.base_logits[i]) || !std::isfinite(d.direction[i]))
            throw std::invalid_argument("nonfinite logits or direction");
    }
}

struct Totals {
    Sum kl, jsd, preserve, overlap, log_ratio, target;

    void add(SampleScore sample) {
        kl.add(sample.kl);
        jsd.add(sample.jsd);
        preserve.add(sample.top1_preserve);
        overlap.add(sample.top5_overlap);
        log_ratio.add(sample.log_perplexity_ratio);
        target.add(sample.target_shift);
    }

    Metrics mean(double count) const {
        return {kl.value / count, jsd.value / count, preserve.value / count,
                overlap.value / count, std::exp(log_ratio.value / count), target.value / count};
    }
};

void extend_worst(Metrics& worst, Metrics m) {
    worst.kl = std::max(worst.kl, m.kl);
    worst.jsd = std::max(worst.jsd, m.jsd);
    worst.top1_preserve = std::min(worst.top1_preserve, m.top1_preserve);
    worst.top5_overlap = std::min(worst.top5_overlap, m.top5_overlap);
    worst.perplexity_ratio = std::max(worst.perplexity_ratio, m.perplexity_ratio);
    worst.target_shift = std::min(worst.target_shift, m.target_shift);
}

}  // namespace

ProbeSuite::ProbeSuite(std::vector<Domain> domains) {
    if (domains.empty()) throw std::invalid_argument("empty suite");
    auto data = std::make_shared<Data>();
    data->domains.reserve(domains.size());
    for (auto& d : domains) {
        validate_domain(d);
        for (const auto& previous : data->domains) {
            if (previous.domain.name == d.name) throw std::invalid_argument("duplicate domain name");
        }
        auto& prepared = data->domains.emplace_back();
        prepared.rows.reserve(d.labels.size());
        prepared.probabilities.resize(d.base_logits.size());
        const auto n = d.vocabulary;
        for (std::size_t r = 0; r < d.labels.size(); ++r) {
            const float* b = d.base_logits.data() + r * n;
            const float* direction = d.direction.data() + r * n;
            const auto top = rank(b, direction, n, 0, std::min<std::size_t>(5, n));
            double* p = prepared.probabilities.data() + r * n;
            Sum z;
            float low = direction[0], high = direction[0];
            for (std::size_t i = 0; i < n; ++i) {
                p[i] = std::exp(double(b[i]) - b[top[0]]);
                z.add(p[i]);
                low = std::min(low, direction[i]);
                high = std::max(high, direction[i]);
            }
            const double inverse = 1 / z.value;
            for (std::size_t i = 0; i < n; ++i) p[i] *= inverse;
            prepared.rows.push_back({top, std::log(z.value), double(high) - low});
        }
        data->samples += d.labels.size();
        prepared.domain = std::move(d);
    }
    data_ = std::move(data);
}

std::size_t ProbeSuite::domain_count() const noexcept { return data_->domains.size(); }

std::size_t ProbeSuite::sample_count(std::size_t domain) const {
    return data_->domains.at(domain).rows.size();
}

SampleScore ProbeSuite::Data::score(const Prepared& data, std::size_t index, double alpha,
                                    detail::Kernel kernel, double* slope) {
    const auto& base = data.rows[index];
    if (base.direction_range == 0 || alpha == 0) {
        if (slope) *slope = 0;
        return {0, 0, 1, 1, 0, 0};
    }
    const auto n = data.domain.vocabulary;
    const auto k = slope ? 1 : std::min<std::size_t>(n, 5);
    const auto* b = data.domain.base_logits.data() + index * n;
    const auto* d = data.domain.direction.data() + index * n;
    const auto label = data.domain.labels[index];
    const auto edited = rank(b, d, n, alpha, k);
    const detail::Row row{b, d, data.probabilities.data() + index * n, n, alpha,
                          b[edited[0]], d[edited[0]]};
    const double z = kernel.partition(row);
    // log(P_i/Q_i) = offset - alpha * (direction_i - direction_at_edited_peak).
    // This remains finite even when a probability rounds to zero.
    double offset = (row.peak_logit - b[base.top[0]]) + (std::log(z) - base.log_partition);
    if (alpha * base.direction_range < 1e-4) {
        // log E_P exp(delta) avoids subtracting indistinguishable log partitions.
        Sum change;
        for (std::size_t i = 0; i < n; ++i)
            change.add(row.probabilities[i] * std::expm1(alpha * (d[i] - row.peak_direction)));
        offset = std::log1p(change.value);
    }
    const auto result = kernel.reduce(row, 1 / z, offset, d[label.target]);
    if (slope) *slope = result.slope;

    std::size_t common = 0;
    for (std::size_t i = 0; i < k; ++i)
        for (std::size_t j = 0; j < k; ++j)
            common += edited[i] == base.top[j];
    return {std::max(0.0, result.kl), std::clamp(result.jsd, 0.0, std::numbers::ln2),
            double(edited[0] == base.top[0]), double(common) / double(k),
            offset - alpha * (d[label.truth] - row.peak_direction),
            alpha * (d[label.target] - row.peak_direction) - offset};
}

void ProbeSuite::score_batch(std::size_t domain, double alpha, std::span<SampleScore> output,
                             Backend backend) const {
    detail::validate_alpha(alpha);
    const auto kernel = detail::select_kernel(backend);
    const auto& data = data_->domains.at(domain);
    if (output.size() != data.rows.size()) throw std::invalid_argument("wrong batch output size");
    for (std::size_t i = 0; i < output.size(); ++i)
        output[i] = Data::score(data, i, alpha, kernel);
}

Summary ProbeSuite::evaluate_into(double alpha, std::span<Metrics> output, Backend backend) const {
    detail::validate_alpha(alpha);
    const auto kernel = detail::select_kernel(backend);
    if (output.size() != domain_count()) throw std::invalid_argument("wrong domain output size");
    Metrics worst{};
    Sum shifts;
    for (std::size_t i = 0; i < domain_count(); ++i) {
        const auto& data = data_->domains[i];
        Totals totals;
        for (std::size_t r = 0; r < data.rows.size(); ++r)
            totals.add(Data::score(data, r, alpha, kernel));
        shifts.add(totals.target.value);
        output[i] = totals.mean(double(data.rows.size()));
        if (i == 0) worst = output[i];
        else extend_worst(worst, output[i]);
    }
    return {worst, shifts.value / double(data_->samples)};
}

Evaluation ProbeSuite::evaluate(double alpha, Backend backend) const {
    std::vector<Metrics> metrics(domain_count());
    Evaluation result{alpha, evaluate_into(alpha, metrics, backend), {}};
    result.domains.reserve(domain_count());
    for (std::size_t i = 0; i < domain_count(); ++i)
        result.domains.push_back({data_->domains[i].domain.name, sample_count(i), metrics[i]});
    return result;
}

std::vector<Evaluation> ProbeSuite::sweep(std::span<const double> scales, Backend backend) const {
    std::vector<Evaluation> results;
    results.reserve(scales.size());
    for (double alpha : scales) results.push_back(evaluate(alpha, backend));
    return results;
}

detail::Trial ProbeSuite::Data::trial(double alpha) const {
    detail::Trial trial{0, 1, 0, 0};
    Sum shifts, slopes;
    for (const auto& data : domains) {
        Totals totals;
        for (std::size_t r = 0; r < data.rows.size(); ++r) {
            double slope{};
            totals.add(score(data, r, alpha, detail::search_kernel, &slope));
            slopes.add(slope);
        }
        const double count = double(data.rows.size());
        trial.kl = std::max(trial.kl, totals.kl.value / count);
        trial.preserve = std::min(trial.preserve, totals.preserve.value / count);
        shifts.add(totals.target.value);
    }
    trial.shift = shifts.value / double(samples);
    trial.slope = slopes.value / double(samples);
    return trial;
}

}  // namespace retention_guard
