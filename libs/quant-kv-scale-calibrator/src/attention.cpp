#include "kvcal/attention.hpp"
#include "detail.hpp"

namespace kvcal {
namespace {

struct Problem {
    AttentionShape shape;
    std::span<const float> queries;
    std::size_t tokens, rows, sharing;

    Problem(AttentionShape s, std::span<const float> q, std::span<const float> keys)
        : shape(s), queries(q) {
        detail::require(s.kv_heads && s.query_heads && s.channels && s.query_heads % s.kv_heads == 0,
                        "invalid attention dimensions");
        const auto stride = detail::product(s.kv_heads, s.channels);
        detail::require(!keys.empty() && keys.size() % stride == 0, "invalid keys");
        detail::require(!q.empty() && q.size() % detail::product(s.query_heads, s.channels) == 0,
                        "invalid queries");
        detail::check_input(keys);
        detail::check_input(q);
        tokens = keys.size() / stride;
        rows = q.size() / s.channels;
        sharing = s.query_heads / s.kv_heads;
    }

    std::size_t index(std::size_t row, std::size_t token) const {
        return token * shape.kv_heads + (row % shape.query_heads) / sharing;
    }
};

void check_tensor(std::span<const float> tensor, std::size_t n) {
    detail::require(tensor.size() == n, "incompatible KV tensors");
    detail::check_input(tensor);
}

// Keep log probabilities for KL even when individual probabilities underflow.
void log_softmax(std::span<double> x) {
    const double peak = *std::max_element(x.begin(), x.end());
    double sum = 0;
    for (double v : x) sum += std::exp(v - peak);
    const double normalizer = std::log(sum);
    for (double& v : x) v = (v - peak) - normalizer;
}

double divergence(std::span<const double> ref, std::span<const double> approx) {
    double kl = 0;
    for (std::size_t i = 0; i < ref.size(); ++i)
        kl += std::exp(ref[i]) * (ref[i] - approx[i]);
    return std::max(0.0, kl);
}

void scores(const Problem& p, std::size_t row, std::span<const float> keys, std::span<double> logp) {
    const auto d = p.shape.channels;
    const double divisor = std::sqrt(static_cast<double>(d));
    for (std::size_t t = 0; t < p.tokens; ++t) {
        const auto offset = p.index(row, t) * d;
        double dot = 0;
        for (std::size_t j = 0; j < d; ++j)
            dot += static_cast<double>(p.queries[row * d + j]) * keys[offset + j];
        logp[t] = dot / divisor;
    }
    log_softmax(logp);
}

void mix(const Problem& p, std::size_t row, std::span<const double> logp,
         std::span<const float> values, std::span<double> out) {
    std::fill(out.begin(), out.end(), 0.0);
    for (std::size_t t = 0; t < p.tokens; ++t) {
        const double prob = std::exp(logp[t]);
        const auto offset = p.index(row, t) * out.size();
        for (std::size_t j = 0; j < out.size(); ++j)
            out[j] += prob * values[offset + j];
    }
}

} // namespace

std::vector<double> attention(AttentionShape shape, std::span<const float> queries,
                              std::span<const float> keys, std::span<const float> values) {
    const Problem p(shape, queries, keys);
    check_tensor(values, keys.size());
    std::vector<double> result(queries.size()), logp(p.tokens);
    for (std::size_t row = 0; row < p.rows; ++row) {
        scores(p, row, keys, logp);
        mix(p, row, logp, values, std::span(result).subspan(row * shape.channels, shape.channels));
    }
    return result;
}

std::vector<double> attention_weights(AttentionShape shape, std::span<const float> queries,
                                      std::span<const float> keys) {
    const Problem p(shape, queries, keys);
    std::vector<double> weights(p.tokens * shape.kv_heads), logp(p.tokens);
    for (std::size_t row = 0; row < p.rows; ++row) {
        scores(p, row, keys, logp);
        for (std::size_t t = 0; t < p.tokens; ++t)
            weights[p.index(row, t)] += std::exp(logp[t]);
    }
    const auto count = static_cast<double>(p.rows / shape.kv_heads);
    for (double& w : weights) w /= count;
    return weights;
}

Distortion verify_attention(AttentionShape shape, std::span<const float> queries,
                            std::span<const float> keys, std::span<const float> values,
                            std::span<const float> reconstructed_keys,
                            std::span<const float> reconstructed_values) {
    const Problem p(shape, queries, keys);
    check_tensor(values, keys.size());
    check_tensor(reconstructed_keys, keys.size());
    check_tensor(reconstructed_values, keys.size());
    std::vector<double> logp(p.tokens), logq(p.tokens), ref(shape.channels), test(shape.channels);
    Distortion report{};
    for (std::size_t row = 0; row < p.rows; ++row) {
        scores(p, row, keys, logp);
        scores(p, row, reconstructed_keys, logq);
        report.attention_kl += divergence(logp, logq);
        mix(p, row, logp, values, ref);
        mix(p, row, logq, reconstructed_values, test);
        for (std::size_t d = 0; d < shape.channels; ++d) {
            const double diff = ref[d] - test[d];
            report.signal_energy += ref[d] * ref[d];
            report.error_energy += diff * diff;
            report.max_abs_err = std::max(report.max_abs_err, std::abs(diff));
        }
        log_softmax(ref);
        log_softmax(test);
        report.kl += divergence(ref, test);
    }
    report.kl /= static_cast<double>(p.rows);
    report.attention_kl /= static_cast<double>(p.rows);
    report.rmse = std::sqrt(report.error_energy / static_cast<double>(queries.size()));
    report.sqnr_db = report.error_energy == 0 ? std::numeric_limits<double>::infinity() :
        10 * std::log10(report.signal_energy / report.error_energy);
    return report;
}

} // namespace kvcal
