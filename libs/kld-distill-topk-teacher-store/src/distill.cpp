// SPDX-License-Identifier: MIT
#include "internal.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#if defined(KLD_HAS_AVX2) && defined(_MSC_VER)
#include <intrin.h>
#include <immintrin.h>
#endif

namespace kld {
namespace {
bool detect_avx2() noexcept {
#if !defined(KLD_HAS_AVX2)
    return false;
#elif defined(_MSC_VER)
    int regs[4]{};
    __cpuid(regs, 0);
    if (regs[0] < 7) return false;
    __cpuidex(regs, 1, 0);
    constexpr int required = (1 << 12) | (1 << 27) | (1 << 28); // FMA, OSXSAVE, AVX
    if ((regs[2] & required) != required || (_xgetbv(0) & 6) != 6) return false;
    __cpuidex(regs, 7, 0);
    return (regs[1] & (1 << 5)) != 0;
#else
    // The x86 compiler runtime also checks OS support for the YMM registers.
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
}

const detail::Kernels& select(Options options) {
    detail::check_temperature(options.temperature);
    if (options.tail != Tail::Lumped && options.tail != Tail::Uniform)
        throw std::invalid_argument("invalid tail mode");
    if (options.backend == Backend::Scalar) return detail::scalar;
    if (options.backend != Backend::Auto && options.backend != Backend::AVX2)
        throw std::invalid_argument("invalid backend");
    if (options.backend == Backend::AVX2 && !avx2_available())
        throw std::runtime_error("AVX2 and FMA are unavailable");
    return detail::automatic();
}

double contribution(double p, double log_q) {
    return p > 0 ? p * (std::log(p) - log_q) : 0.0;
}

using Ids = std::array<std::uint32_t, top_k>;

// Iterate the complement without a vocabulary-sized mask or per-element lookup.
template<class Function>
void tail_runs(const Ids& sorted, std::size_t vocab, Function visit) {
    std::size_t start = 0;
    for (auto id : sorted) {
        if (start < id) visit(start, id - start);
        start = static_cast<std::size_t>(id) + 1;
    }
    if (start < vocab) visit(start, vocab - start);
}

double dense_row(const Record& teacher, std::uint32_t vocab, const float* z, double* g,
                 Options options, const detail::Kernels& kernel) {
    const auto p = detail::target(teacher, vocab, options.temperature, false, kernel);
    const double inv_t = 1.0 / options.temperature;
    std::array<float, top_k> top{};
    Ids ids{};
    for (std::size_t i = 0; i < top_k; ++i) {
        ids[i] = teacher.top[i].token_id;
        top[i] = z[ids[i]];
    }
    std::sort(ids.begin(), ids.end());

    // Normalize each part about its own maximum. The conditional distribution
    // within the tail remains available even if its global mass underflows.
    const double top_max = kernel.maximum(top.data(), top_k);
    double tail_max = -std::numeric_limits<double>::infinity();
    tail_runs(ids, vocab, [&](auto first, auto n) {
        tail_max = std::max(tail_max, kernel.maximum(z + first, n));
    });
    const double maximum = std::max(top_max, tail_max);
    std::array<double, top_k> top_weights{};
    const auto head = kernel.weights(top.data(), top_weights.data(), top_k, top_max, inv_t);
    detail::Stats tail{};
    tail_runs(ids, vocab, [&](auto first, auto n) {
        const auto s = kernel.weights(z + first, g + first, n, tail_max, inv_t);
        tail.mass += s.mass;
        tail.sum_shifted += s.sum_shifted;
    });

    const double tail_shift = (tail_max - maximum) * inv_t;
    const double top_scale = std::exp((top_max - maximum) * inv_t);
    const double tail_scale = std::exp(tail_shift);
    const double sum = top_scale * head.mass + tail_scale * tail.mass;
    const double log_sum = std::log(sum);
    double loss = 0;
    kernel.gradient(top_weights.data(), p.data(), top_k, top_scale / sum, 0, inv_t);
    for (std::size_t i = 0; i < top_k; ++i) {
        loss += contribution(p[i], (top[i] - maximum) * inv_t - log_sum);
        g[teacher.top[i].token_id] = top_weights[i];
    }

    if (vocab > top_k) {
        const double rem = p[top_k];
        double scale = tail_scale / sum;
        double bias = 0;
        if (options.tail == Tail::Lumped) {
            loss += contribution(rem, tail_shift + std::log(tail.mass) - log_sum);
            // dL/dz_j = (Q_tail - P_tail) * Q(j | tail) / T.
            scale -= rem / tail.mass;
        } else {
            const double count = static_cast<double>(vocab - top_k);
            bias = rem / count;
            const double mean_log_q = tail_shift + tail.sum_shifted / count - log_sum;
            loss += contribution(rem, mean_log_q + std::log(count));
        }
        tail_runs(ids, vocab, [&](auto first, auto n) {
            kernel.gradient(g + first, nullptr, n, scale, bias, inv_t);
        });
    }
    return std::max(loss, 0.0);
}
} // namespace

bool avx2_available() noexcept {
    static const bool available = detect_avx2();
    return available;
}

const detail::Kernels& detail::automatic() noexcept {
#ifdef KLD_HAS_AVX2
    if (avx2_available()) return avx2;
#endif
    return scalar;
}

double distill(const Record& teacher, std::span<const float> student,
               std::span<double> gradient, Options options) {
    if (student.size() > UINT32_MAX || student.size() != gradient.size())
        throw std::invalid_argument("invalid student or gradient size");
    return dense_row(teacher, static_cast<std::uint32_t>(student.size()),
                     student.data(), gradient.data(), options, select(options));
}

double distill_batch(std::span<const Record> teachers, std::uint32_t vocab,
                     std::span<const float> students, std::span<double> gradients,
                     Options options) {
    if (vocab < top_k || students.size() != gradients.size() ||
        students.size() % vocab || students.size() / vocab != teachers.size())
        throw std::invalid_argument("invalid batch shape");
    const auto& kernel = select(options);
    double loss = 0;
    for (const auto& r : teachers) {
        loss += dense_row(r, vocab, students.data(), gradients.data(), options, kernel);
        students = students.subspan(vocab);
        gradients = gradients.subspan(vocab);
    }
    return loss;
}

double distill_buckets(const Record& teacher, std::uint32_t vocab,
                       std::span<const float> z, std::span<double> g, Options options) {
    if (vocab <= top_k || z.size() != top_k + 1 || g.size() != top_k + 1 ||
        options.tail != Tail::Lumped)
        throw std::invalid_argument("expected 65 logits and lumped tail");
    const auto& kernel = select(options);
    const auto p = detail::target(teacher, vocab, options.temperature, true, kernel);
    const double inv_t = 1.0 / options.temperature;
    const double maximum = kernel.maximum(z.data(), z.size());
    const auto stats = kernel.weights(z.data(), g.data(), z.size(), maximum, inv_t);
    const double log_sum = std::log(stats.mass);
    double loss = 0;
    for (std::size_t i = 0; i < z.size(); ++i)
        loss += contribution(p[i], (z[i] - maximum) * inv_t - log_sum);
    kernel.gradient(g.data(), p.data(), z.size(), 1.0 / stats.mass, 0, inv_t);
    return std::max(loss, 0.0);
}
} // namespace kld
