#pragma once

#include <mixed_kld/divergence.hpp>

#include <algorithm>
#include <cmath>
#include <numbers>

namespace mixed_kld::detail {

struct Row {
    Logits logits;
    double* weights;
    double peak;
    double log_sum;
    double scale;

    double log_prob(std::size_t i) const noexcept {
        return (static_cast<double>(logits[i]) - peak) - log_sum;
    }
};

struct PairSums {
    double forward = 0;
    double reverse = 0;
    double jsd = 0;
};

struct Sums {
    PairSums fp;
    PairSums mid;
    double baseline = 0;
};

// Reused for the reference computation and the remainder of a SIMD row.
inline void add_pair(PairSums& sums, double p, double lp, double q, double lq) {
    sums.forward += p * (lp - lq);
    sums.reverse += q * (lq - lp);
    if (p + q > 0 && lp != lq) {
        const double lm = std::log(p + q) - std::numbers::ln2;
        sums.jsd += 0.5 * (p * (lp - lm) + q * (lq - lm));
    }
}

inline void add_token(Sums& sums, const Row& fp, const Row& mid, const Row& c, std::size_t i) {
    const double p = fp.weights[i] * fp.scale;
    const double m = mid.weights[i] * mid.scale;
    const double q = c.weights[i] * c.scale;
    const double lp = fp.log_prob(i);
    const double lm = mid.log_prob(i);
    const double lq = c.log_prob(i);
    add_pair(sums.fp, p, lp, q, lq);
    add_pair(sums.mid, m, lm, q, lq);
    sums.baseline += p * (lp - lm);
}

using Normalize = double (*)(Logits, double, double*);
using Compare = Sums (*)(const Row&, const Row&, const Row&);
using WriteLogs = void (*)(const Row&, double*);

double scalar_normalize(Logits, double, double*);
Sums scalar_compare(const Row&, const Row&, const Row&);
void scalar_write_logs(const Row&, double*);

#ifdef MIXED_KLD_HAS_AVX2
double avx2_normalize(Logits, double, double*);
Sums avx2_compare(const Row&, const Row&, const Row&);
void avx2_write_logs(const Row&, double*);
#endif

inline double perplexity_delta(double teacher_nll, double candidate_nll) {
    const double high = std::max(teacher_nll, candidate_nll);
    const double diff = candidate_nll - teacher_nll;
    // Avoid subtracting two nearly equal exponentials.
    return std::copysign(std::exp(high) * -std::expm1(-std::abs(diff)), diff);
}

} // namespace mixed_kld::detail
