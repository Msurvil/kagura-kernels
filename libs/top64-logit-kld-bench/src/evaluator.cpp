// SPDX-License-Identifier: MIT
#include "kernels.hpp"

#include <numbers>

namespace top64 {
namespace {

constexpr double ln2 = std::numbers::ln2_v<double>;

// Recover centered log probabilities without subtracting large, nearly
// equal absolute log-sum-exp and logit values. Keep log probabilities
// available even where exp() underflows.
struct Distribution {
    const TopKRecord& record;
    std::array<double, k> mass;
    double maximum, shift;

    explicit Distribution(const TopKRecord& r) : record(r), maximum(r.logits[0]) {
        double rest = 0;
        mass[0] = 1;
        for (std::size_t i = 1; i < k; ++i) {
            mass[i] = std::exp(r.logits[i] - maximum);
            rest += mass[i];
        }
        const double scale = (1 - r.tail_prob) / (1 + rest);
        for (auto& x : mass) x *= scale;
        shift = std::log1p(rest) - std::log1p(-r.tail_prob);
    }
    double log_prob(float value) const noexcept { return (value - maximum) - shift; }
};

// Values below the normal range are too small to recover a reliable
// omitted log mass. Using a larger denominator is conservative for KL.
double log_mass(double x) noexcept {
    return std::log(std::max(x, std::numeric_limits<double>::min()));
}

struct Divergence {
    double kl = 0, js = 0;
    void add(double p, double logp, double q, double logq) noexcept {
        kl += p * (logp - logq);
        if (p != q) {
            const double log_mid = log_mass(0.5 * (p + q));
            js += 0.5 * (p * (logp - log_mid) + q * (logq - log_mid));
        }
    }
    void group(double p, double q) noexcept { add(p, log_mass(p), q, log_mass(q)); }
};

// Map candidate IDs to ranks. Half load, no tombstones or reserved ID.
// The rank sentinel fits in one byte.
struct RankTable {
    static constexpr std::size_t slots = 2 * k;
    std::array<std::uint8_t, slots> ranks;
    const detail::Ids& ids;

    static std::size_t bucket(std::uint32_t id) noexcept {
        return (id * 0x9e3779b9u) >> 25;
    }
    explicit RankTable(const detail::Ids& keys) : ids(keys) {
        ranks.fill(k);
        for (std::size_t i = 0; i < k; ++i) {
            auto pos = bucket(ids[i]);
            while (ranks[pos] != k) pos = (pos + 1) % slots;
            ranks[pos] = static_cast<std::uint8_t>(i);
        }
    }
    std::size_t find(std::uint32_t id) const noexcept {
        auto pos = bucket(id);
        while (ranks[pos] != k && ids[ranks[pos]] != id) pos = (pos + 1) % slots;
        return ranks[pos];
    }
};

} // namespace

Comparison compare_sparse_records(const TopKRecord& reference, const TopKRecord& candidate,
                                  std::uint32_t vocab_size, std::optional<float> min_cand_logit,
                                  Backend backend) {
    if (vocab_size < k || reference.target_token_id != candidate.target_token_id ||
        reference.target_token_id >= vocab_size)
        throw std::invalid_argument("incompatible vocabulary or target");
    if (min_cand_logit && (!std::isfinite(*min_cand_logit) ||
        *min_cand_logit > std::min(candidate.logits.back(), candidate.target_logit)))
        throw std::invalid_argument("invalid candidate logit floor");

    const auto& ops = detail::kernels(backend);
    const Distribution p(reference), q(candidate);
    const RankTable table(candidate.ids);
    const auto omitted = vocab_size - k;
    const double n = static_cast<double>(omitted);
    const double t = reference.tail_prob, u = candidate.tail_prob;
    const double avg_p = omitted ? t / n : 0, avg_q = omitted ? u / n : 0;
    const double log_n = omitted ? std::log(n) : 0;
    const double log_avg_p = t > 0 ? std::log(t) - log_n : log_mass(0);
    const double log_avg_q = u > 0 ? std::log(u) - log_n : log_mass(0);
    const double floor = min_cand_logit ? q.log_prob(*min_cand_logit) : 0;
    // Allow for rounded tail probabilities and the conditioning of 1-tail.
    const double guard = std::numeric_limits<double>::epsilon() *
                         (512 + 8 / (1 - t) + 8 / (1 - u));
    if (omitted && min_cand_logit && floor > log_mass(avg_q) + guard * (1 + std::abs(floor)))
        throw std::invalid_argument("candidate floor exceeds mean tail probability");

    Divergence shared, estimate;
    double a = 0, b = 0, missing_ceiling = 0;
    std::size_t unmatched = 0, top5 = 0;
    std::array<bool, k> matched{};
    std::array<float, k> aligned{};
    for (std::size_t i = 0; i < k; ++i) {
        const auto j = table.find(reference.ids[i]);
        const auto lp = p.log_prob(reference.logits[i]);
        if (j != k) {
            matched[j] = true;
            aligned[i] = candidate.logits[j];
            top5 += (i < 5 && j < 5);
            shared.add(p.mass[i], lp, q.mass[j], q.log_prob(candidate.logits[j]));
        } else {
            ++unmatched;
            a += p.mass[i];
            estimate.add(p.mass[i], lp, avg_q, log_avg_q);
            missing_ceiling += p.mass[i] * (lp - floor);
        }
    }
    if (unmatched > omitted) throw std::invalid_argument("union exceeds vocabulary");
    for (std::size_t j = 0; j < k; ++j) {
        if (matched[j]) continue;
        b += q.mass[j];
        estimate.add(avg_p, log_avg_p, q.mass[j], q.log_prob(candidate.logits[j]));
    }
    const double both = static_cast<double>(omitted - unmatched);
    Divergence unseen;
    unseen.add(avg_p, log_avg_p, avg_q, log_avg_q);
    estimate.kl += shared.kl + both * unseen.kl;
    estimate.js += shared.js + both * unseen.js;

    // Partition the complement of the intersection into P-only and the
    // rest. The unknown Q mass on P-only is at most u. The minimum of
    // both grouped divergences is at proportional masses, clipped to u.
    Divergence lower = shared;
    if (a * b > t * u) {
        lower.group(a, u);
        lower.group(t, b);
    } else {
        lower.group(a + t, b + u);
    }

    Comparison out;
    out.kl_shared = shared.kl;
    out.js_shared = shared.js;
    out.kl_lower = std::max(0.0, lower.kl - guard * (1 + std::abs(lower.kl)));
    out.kl_upper = std::numeric_limits<double>::infinity();
    if (min_cand_logit || !omitted) {
        // Each unseen p_i <= min(t, p_64). The floor bounds every log q_i.
        const double log_cap = std::min(log_mass(t), p.log_prob(reference.logits.back()));
        const double ceiling = shared.kl + missing_ceiling + t * (log_cap - floor);
        out.kl_upper = std::max(out.kl_lower, ceiling + guard * (1 + std::abs(ceiling)));
    }
    out.kl = std::clamp(estimate.kl, out.kl_lower, out.kl_upper);
    out.js_lower = std::clamp(lower.js - guard, 0.0, ln2);
    const double js_cap = shared.js + 0.5 * ln2 * (a + t + b + u);
    out.js_upper = std::clamp(js_cap + guard, out.js_lower, ln2);
    out.js = std::clamp(estimate.js, out.js_lower, out.js_upper);
    out.top1_match = reference.ids[0] == candidate.ids[0];
    out.top5_overlap = static_cast<double>(top5) / 5;
    out.top1_prob_delta = q.mass[0] - p.mass[0];
    out.reference_nll = -p.log_prob(reference.target_logit);
    out.candidate_nll = -q.log_prob(candidate.target_logit);
    out.target_nll_delta = out.candidate_nll - out.reference_nll;

    const auto products = ops.products(reference.logits.data(), candidate.logits.data(), aligned.data());
    if (products.pp == 0 || products.qq == 0)
        out.cosine_similarity = products.pp == products.qq ? 1 : 0;
    else
        out.cosine_similarity = std::clamp(products.dot / std::sqrt(products.pp * products.qq), -1.0, 1.0);
    return out;
}

} // namespace top64
