// SPDX-License-Identifier: MIT
#include <spec_verify/philox.hpp>
#include <spec_verify/verify.hpp>
#include "detail.hpp"

#include <cmath>
#include <cstddef>
#include <limits>

namespace spec_verify {

bool valid(const Batch& b) noexcept {
    if (!b.target || !b.proposals || !b.results || b.batch_size <= 0 ||
        b.vocab_size <= 0 || b.steps < 1 || b.steps > 8) return false;
    if (b.mode != Mode::greedy && (b.mode != Mode::sample || !b.draft)) return false;
    if (b.format != Format::logits && b.format != Format::probabilities) return false;
    const auto items = static_cast<std::size_t>(b.batch_size);
    const auto limit = std::numeric_limits<std::size_t>::max();
    return items <= limit / sizeof(Result) &&
           items <= limit / sizeof(float) / b.vocab_size / (b.steps + 1) &&
           (b.sequence_ids ||
            (items - 1) <= std::numeric_limits<std::uint64_t>::max() - b.sequence_base);
}

namespace {

template<bool Logits>
int peak(const float* values, int n) {
    int best = -1;
    float high = Logits ? -std::numeric_limits<float>::infinity() : 0.0f;
    for (int i = 0; i < n; ++i) {
        const float value = values[i];
        if (!(value < std::numeric_limits<float>::infinity()) || (!Logits && value < 0))
            return -1;
        if (value > high) {
            high = value;
            best = i;
        }
    }
    return best;
}

template<bool Logits>
struct Row {
    const float* values;
    double high = 0;
    double total = 0;

    double weight(int i) const {
        if constexpr (Logits) return std::exp(static_cast<double>(values[i]) - high);
        return values[i];
    }

    bool normalize(int n) {
        if constexpr (Logits) {
            const int best = peak<true>(values, n);
            if (best < 0) return false;
            high = values[best];
        }
        for (int i = 0; i < n; ++i) {
            const double w = weight(i);
            if constexpr (!Logits) {
                if (!(w >= 0 && std::isfinite(w))) return false;
            }
            total += w;
        }
        return total > 0;
    }
};

// Strict upper bound in token order. Roundoff at the final CDF boundary
// must never select a masked token.
template<class Mass>
int select_token(int n, double total, double u, const Mass& mass) {
    const double threshold = total * u;
    double cumulative = 0;
    int last = -1;
    for (int i = 0; i < n; ++i) {
        const double w = mass(i);
        if (w > 0) {
            last = i;
            cumulative += w;
            if (threshold < cumulative) break;
        }
    }
    return last;
}

template<int M, bool Logits, bool Greedy>
Result verify_item(const Batch& b, std::size_t item) {
    const int steps = M == 0 ? b.steps : M;
    const int n = b.vocab_size;
    const auto seq = detail::sequence(b, item);
    const auto* target = b.target + item * (steps + 1) * n;
    const auto* proposals = b.proposals + item * steps;
    for (int i = 0; i <= steps; ++i, target += n) {
        const bool extra = i == steps;
        const int x = extra ? 0 : proposals[i];
        if (x < 0 || x >= n) return invalid_result;
        if constexpr (Greedy) {
            const int best = peak<Logits>(target, n);
            if (extra || best != x) return detail::finish<M>(b, item, i, best);
        } else {
            Row<Logits> p{target};
            if (!p.normalize(n)) return invalid_result;
            if (extra) {
                const auto token = select_token(n, p.total, uniform(b.seed, seq, i, Draw::bonus),
                                                [&](int j) { return p.weight(j); });
                return detail::finish<M>(b, item, i, token);
            }
            Row<Logits> q{b.draft + (item * steps + i) * n};
            if (!q.normalize(n) || q.weight(x) == 0) return invalid_result;

            // Cross-multiply both the acceptance ratio and the residual.
            // The common factor sum(p)*sum(q) cancels in the categorical draw.
            const double px = p.weight(x) * q.total;
            const double qx = q.weight(x) * p.total;
            if (px >= qx || uniform(b.seed, seq, i, Draw::accept) * qx < px) continue;

            const auto residual = [&](int j) {
                const double d = p.weight(j) * q.total - q.weight(j) * p.total;
                return d > 0 ? d : 0.0;
            };
            double sum = 0;
            for (int j = 0; j < n; ++j) sum += residual(j);
            const auto token = select_token(n, sum, uniform(b.seed, seq, i, Draw::bonus), residual);
            return detail::finish<M>(b, item, i, token);
        }
    }
    return invalid_result;
}

template<int M, bool Logits, bool Greedy>
void run(const Batch& b) {
    for (int i = 0; i < b.batch_size; ++i)
        b.results[i] = verify_item<M, Logits, Greedy>(b, i);
}

template<int M, bool Logits>
void dispatch_mode(const Batch& b) {
    if (b.mode == Mode::greedy) run<M, Logits, true>(b);
    else run<M, Logits, false>(b);
}

template<int M>
void dispatch(const Batch& b) {
    if (b.format == Format::logits) dispatch_mode<M, true>(b);
    else dispatch_mode<M, false>(b);
}

} // namespace

bool verify(const Batch& batch) noexcept {
    if (!valid(batch)) return false;
    if (batch.steps == 5) dispatch<5>(batch);
    else dispatch<0>(batch);
    return true;
}

} // namespace spec_verify
