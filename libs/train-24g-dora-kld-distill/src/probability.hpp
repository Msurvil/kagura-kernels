#pragma once

#include "detail.hpp"
#include "lanes.hpp"

#include <array>
#include <stdexcept>

namespace dora::detail {
namespace {

constexpr double ln2 = 0x1.62e42fefa39efp-1;
constexpr double ln2_low = 2.3190468138462996e-17;

// On a max-shifted softmax the argument is nonpositive. Reduce to
// [-ln(2)/2, ln(2)/2] and keep the scale normal until the last multiply.
template<class T>
T exp_shifted(T x) {
    x = maximum(x, T(-746.0));
    const T k = floor_lanes(madd(x, T(1.0 / ln2), T(0.5)));
    T r = madd(T(0.0) - k, T(ln2), x);
    r = madd(T(0.0) - k, T(ln2_low), r);
    T p(1.0 / 87178291200.0);
    p = madd(p, r, T(1.0 / 6227020800.0));
    p = madd(p, r, T(1.0 / 479001600.0));
    p = madd(p, r, T(1.0 / 39916800.0));
    p = madd(p, r, T(1.0 / 3628800.0));
    p = madd(p, r, T(1.0 / 362880.0));
    p = madd(p, r, T(1.0 / 40320.0));
    p = madd(p, r, T(1.0 / 5040.0));
    p = madd(p, r, T(1.0 / 720.0));
    p = madd(p, r, T(1.0 / 120.0));
    p = madd(p, r, T(1.0 / 24.0));
    p = madd(p, r, T(1.0 / 6.0));
    p = madd(p, r, T(0.5));
    p = madd(p, r, T(1.0));
    p = madd(p, r, T(1.0));
    return (p * power_two(k + 64.0)) * 0x1p-64;
}

// Inputs are probabilities or sums of two probabilities. Zero gets
// log(1) as a placeholder for terms multiplied by zero. Scaling by 2^54
// lets the exponent extraction handle even the least positive subnormal.
template<class T>
T probability_log(T x) {
    const T scaled = positive_or(x, x, T(1.0)) * 0x1p54;
    T e = exponent_of(scaled);
    T m = scaled * power_two(T(0.0) - e);
    const T shift = m - 0x1.6a09e667f3bcdp0;
    m = positive_or(shift, m * 0.5, m);
    e = positive_or(shift, e + 1.0, e) - 54.0;
    // log(m) = 2 atanh(z), |z| <= 0.172.
    const T z = (m - 1.0) / (m + 1.0);
    const T square = z * z;
    T p(1.0 / 21.0);
    for (int j = 19; j >= 1; j -= 2)
        p = madd(p, square, T(1.0 / static_cast<double>(j)));
    return madd(e, T(ln2), madd(e, T(ln2_low), (2.0 * z) * p));
}

template<class V>
double exponentiate(std::size_t n, double* values, double peak, double temperature) {
    return reduce<V>(n, [=](std::size_t i, auto sum) {
        using T = decltype(sum);
        const T mass = exp_shifted((load<T>(values + i) - peak) / temperature);
        store(values + i, mass);
        return sum + mass;
    });
}

template<class V>
Loss distill_impl(const Teacher& teacher, std::span<const double> logits,
                  double* grad, LossOptions options, double teacher_mass) {
    const auto [temperature, alpha, beta] = options;
    const auto n = logits.size();
    const auto k = teacher.indices.size();
    const auto count = k + (k < n);
    using Buckets = std::array<double, top_k + 1>;
    Buckets p, scores, q, kl, js_teacher, js_student, derivatives{};

    // For T > 1 the difference between two opposite finite logits may
    // overflow even when their temperature-scaled difference fits.
    const double prescale = temperature > 1.0 ? 0.5 : 1.0;
    const double divisor = temperature * prescale;
    transform<V>(n, grad, logits.data(), [=](std::size_t, auto v) {
        if (!finite_lanes(v)) throw std::invalid_argument("nonfinite logit");
        return v * prescale;
    });
    for (std::size_t i = 0; i < k; ++i) {
        const auto id = teacher.indices[i];
        p[i] = teacher.probabilities[i] / teacher_mass;
        scores[i] = grad[id];
        grad[id] = -std::numeric_limits<double>::infinity();
    }

    // Normalize the omitted logits separately. Their conditional distribution
    // is needed even when the entire student tail underflows relative to a top ID.
    const double tail_peak = largest<V>(n, grad);
    const double peak = std::max(tail_peak, largest<V>(k, scores.data()));
    transform<V>(k, scores.data(), scores.data(), [=](std::size_t, auto v) {
        return (v - peak) / divisor;
    });
    double tail_sum = 0.0;
    if (k < n) {
        tail_sum = exponentiate<V>(n, grad, tail_peak, divisor);
        scores[k] = (tail_peak - peak) / divisor + std::log(tail_sum);
        p[k] = teacher.tail / teacher_mass;
    }

    const double bucket_peak = largest<V>(count, scores.data());
    std::copy_n(scores.data(), count, q.data());
    const double sum = exponentiate<V>(count, q.data(), bucket_peak, 1.0);
    const double log_sum = std::log(sum);
    transform<V>(count, q.data(), q.data(), [&](std::size_t i, auto mass) {
        using T = decltype(mass);
        const T student = mass / sum;
        const T teacher_p = load<T>(p.data() + i);
        const T log_p = probability_log(teacher_p);
        const T log_q = (load<T>(scores.data() + i) - bucket_peak) - log_sum;
        const T log_mix = probability_log(teacher_p + student) - ln2;
        store(kl.data() + i, teacher_p * (log_p - positive_or(teacher_p, log_q, T(0.0))));
        store(js_teacher.data() + i, teacher_p * (log_p - log_mix));
        store(js_student.data() + i, student * (positive_or(student, log_q, T(0.0)) - log_mix));
        return student;
    });
    const auto sum_buckets = [count](const Buckets& bucket) {
        return reduce<V>(count, [&](std::size_t i, auto acc) {
            return acc + load<decltype(acc)>(bucket.data() + i);
        });
    };
    const double divergence = sum_buckets(kl);
    const double center = sum_buckets(js_student);
    const double jsd = 0.5 * (sum_buckets(js_teacher) + center);

    // Apply the softmax Jacobian in bucket space. js_student already
    // contains q * log(q / mix), so no division by tiny q is necessary.
    transform<V>(count, derivatives.data(), q.data(), [&](std::size_t i, auto student) {
        using T = decltype(student);
        const T js = madd(-center, student, load<T>(js_student.data() + i));
        return temperature * madd(alpha, student - load<T>(p.data() + i), (0.5 * beta) * js);
    });
    if (k < n) scale_in_place<V>(n, grad, derivatives[k] / tail_sum);
    for (std::size_t i = 0; i < k; ++i) grad[teacher.indices[i]] = derivatives[i];

    const double weighted = alpha == 0.0 ? beta * jsd : madd(alpha, divergence, beta * jsd);
    return {divergence, jsd, (weighted * temperature) * temperature};
}

} // namespace
} // namespace dora::detail
