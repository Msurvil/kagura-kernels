#pragma once

#include <kld_lora/trainer.hpp>
#include <cfloat>
#include <cmath>

#ifdef __CUDACC__
#define KLD_INLINE __host__ __device__ __forceinline__
#else
#define KLD_INLINE inline
#endif

namespace kld_lora::detail {

void validate(Distillation d);
void validate(LoRA s);

struct Update {
    double lr, beta1, beta2, correction1, correction2, epsilon, decay, limit, scale;
};
Update prepare(const AdamW& opt, int step, double gradient_scale);

// A zero teacher probability makes reverse KL infinite for finite logits.
// Give only those entries positive support before normalizing the row.
template<Loss L>
KLD_INLINE double support(double q) {
    return L == Loss::ReverseKL && q == 0.0 ? 1e-30 : q;
}

// Subtract before scaling to preserve differences near a large common offset.
// Handle opposite-sign DBL_MAX inputs and saturate only an unrepresentable gap.
KLD_INLINE double shifted(double z, double maximum, double temperature) {
    const double diff = z - maximum;
    const double x = diff < -DBL_MAX ? z / temperature - maximum / temperature
                                     : diff / temperature;
    return x < -DBL_MAX ? -DBL_MAX : x;
}

struct Term {
    double loss;
    double score; // p times the partial wrt p, up to a multiple of p
};

template<Loss L>
KLD_INLINE Term term(double p, double log_p, double q) {
    if constexpr (L == Loss::ForwardKL) {
        return {q == 0 ? 0.0 : q * (::log(q) - log_p), 0};
    } else if constexpr (L == Loss::ReverseKL) {
        const double score = p * (log_p - ::log(q));
        return {score, score};
    } else {
        constexpr double ln2 = 0.69314718055994530942;
        if (q == 0) return {0.5 * p * ln2, 0.5 * p * ln2};
        const double log_m = ::log(p + q) - ln2;
        const double score = 0.5 * p * (log_p - log_m);
        return {score + 0.5 * q * (::log(q) - log_m), score};
    }
}

template<Loss L>
KLD_INLINE double derivative(double p, double q, double score, double center, double t) {
    if constexpr (L == Loss::ForwardKL) return (p - q) / t;
    return (score - p * center) / t;
}

KLD_INLINE double clip_factor(double limit, double norm) {
    return limit > 0 && norm > limit ? limit / norm : 1.0;
}

template<class T>
KLD_INLINE void update_one(Update u, double clip, T& param, T grad, T& m, T& v) {
    const double g = grad * u.scale * clip;
    m = static_cast<T>(u.beta1 * m + (1 - u.beta1) * g);
    v = static_cast<T>(u.beta2 * v + (1 - u.beta2) * g * g);
    const double delta = (m / u.correction1) / (::sqrt(v / u.correction2) + u.epsilon);
    param = static_cast<T>(param - u.lr * (delta + u.decay * param));
}

} // namespace kld_lora::detail
#undef KLD_INLINE
