#include "draft_kl/metrics.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>

namespace draft_kl {
namespace {

// Keep tiny contributions when a dense distribution has a long tail.
struct Sum {
    double value = 0.0;
    double correction = 0.0;

    void add(double x) noexcept {
        const double adjusted = x - correction;
        const double next = value + adjusted;
        correction = (next - value) - adjusted;
        value = next;
    }
};

struct Distribution {
    Sum mass;
    double peak = -1.0;
    std::size_t top = 0;

    bool add(std::size_t id, double x) noexcept {
        if (!std::isfinite(x) || x < 0.0 || x > 1.0) {
            return false;
        }
        mass.add(x);
        if (x > peak || (x == peak && id < top)) {
            peak = x;
            top = id;
        }
        return true;
    }

    bool accepts(TopKMass mode) const noexcept {
        return mass.value > 0.0 && mass.value <= 1.0 + mass_tolerance &&
               (mode == TopKMass::Conditional || mass.value >= 1.0 - mass_tolerance);
    }
};

struct Divergences {
    Sum kl;
    Sum jsd;
    bool support_gap = false;

    void add(double p, double q) noexcept {
        if (p == q) {
            return;
        }
        if (p == 0.0 || q == 0.0) {
            support_gap |= q == 0.0;
            kl.add(q);
            jsd.add((0.5 * std::numbers::ln2) * (p + q));
            return;
        }
        // Use p log(p/q) - (p-q) for KL. Each bin is nonnegative and the
        // linear terms sum to zero, including the zero-mass cases above.
        const double delta = p - q;
        const double gap = std::abs(delta);
        const double low = (std::min)(p, q);
        const double sum = p + q;
        if (gap < 1e-4 * low) {
            // Avoid subtracting nearly equal terms or rounding their midpoint.
            // Both series have relative truncation error below double epsilon.
            const double x = delta / q;
            const double y = delta / sum;
            kl.add(delta * x * (0.5 + x * (-1.0 / 6.0 + x * (1.0 / 12.0 - x / 20.0))));
            jsd.add(delta * y * (0.25 + y * y / 24.0));
            return;
        }
        // Reuse log(high/low) in both divergences. The log difference
        // avoids overflow when a nonzero probability is subnormal.
        const double ratio_log = low < (std::numeric_limits<double>::min)()
                                     ? std::log((std::max)(p, q)) - std::log(low)
                                     : std::log1p(gap / low);
        kl.add(p * std::copysign(ratio_log, delta) - delta);
        // Twice the JSD bin is sum * log(2*high/sum) - low * log(high/low).
        jsd.add(0.5 * (sum * std::log1p(gap / sum) - low * ratio_log));
    }

    Metrics result(bool match) const noexcept {
        return {support_gap ? std::numeric_limits<double>::infinity() : kl.value,
                (std::min)(jsd.value, std::numbers::ln2), match};
    }
};

template<class T>
Metrics dense(std::span<const T> target, std::span<const T> draft) noexcept {
    if (target.empty() || target.size() != draft.size()) {
        return {.error = InputError::Size};
    }
    Distribution p, q;
    for (std::size_t i = 0; i < target.size(); ++i) {
        if (!p.add(i, target[i]) || !q.add(i, draft[i])) {
            return {.error = InputError::Probability};
        }
    }
    if (!p.accepts(TopKMass::Unit) || !q.accepts(TopKMass::Unit)) {
        return {.error = InputError::Mass};
    }
    Divergences div;
    for (std::size_t i = 0; i < target.size(); ++i) {
        div.add(target[i] / p.mass.value, draft[i] / q.mass.value);
    }
    return div.result(p.top == q.top);
}

struct TopK {
    std::array<TokenProbability, max_k> sorted;
    Distribution dist;

    InputError prepare(std::span<const TokenProbability> input, TopKMass mode) noexcept {
        if (input.size() < min_k || input.size() > max_k) {
            return InputError::Size;
        }
        // Insert into a bounded, ID-ordered scratch buffer. This also makes
        // summation order independent of the caller's ranking or tie order.
        for (std::size_t i = 0; i < input.size(); ++i) {
            std::size_t j = i;
            while (j > 0 && sorted[j - 1].id > input[i].id) {
                sorted[j] = sorted[j - 1];
                --j;
            }
            if (j > 0 && sorted[j - 1].id == input[i].id) {
                return InputError::DuplicateToken;
            }
            sorted[j] = input[i];
        }
        for (std::size_t i = 0; i < input.size(); ++i) {
            if (!dist.add(sorted[i].id, sorted[i].probability)) {
                return InputError::Probability;
            }
        }
        return dist.accepts(mode) ? InputError::None : InputError::Mass;
    }
};

}  // namespace

bool Metrics::valid() const noexcept {
    return error == InputError::None && kl >= 0.0 && jsd >= 0.0 && jsd <= std::numbers::ln2;
}

Metrics measure_dense(std::span<const double> target, std::span<const double> draft) noexcept {
    return dense(target, draft);
}

Metrics measure_dense(std::span<const float> target, std::span<const float> draft) noexcept {
    return dense(target, draft);
}

Metrics measure_top_k(std::span<const TokenProbability> target,
                      std::span<const TokenProbability> draft, TopKMass mass) noexcept {
    TopK p, q;
    if (const auto error = p.prepare(target, mass); error != InputError::None) {
        return {.error = error};
    }
    if (const auto error = q.prepare(draft, mass); error != InputError::None) {
        return {.error = error};
    }

    Divergences div;
    std::size_t i = 0, j = 0;
    while (i < target.size() || j < draft.size()) {
        const bool take_p = j == draft.size() ||
                            (i < target.size() && p.sorted[i].id <= q.sorted[j].id);
        const bool take_q = i == target.size() ||
                            (j < draft.size() && q.sorted[j].id <= p.sorted[i].id);
        const double a = take_p ? p.sorted[i++].probability / p.dist.mass.value : 0.0;
        const double b = take_q ? q.sorted[j++].probability / q.dist.mass.value : 0.0;
        div.add(a, b);
    }
    return div.result(p.dist.top == q.dist.top);
}

}  // namespace draft_kl
