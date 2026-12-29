// SPDX-License-Identifier: MIT
#include "detail.hpp"

#include <stdexcept>

#if defined(SIMD_CE_HAS_AVX2) && defined(_MSC_VER)
#include <intrin.h>
#endif

namespace simd_ce {
namespace {

bool detect_avx2_fma() noexcept {
#if defined(SIMD_CE_HAS_AVX2) && defined(_MSC_VER)
    int regs[4]{};
    __cpuid(regs, 0);
    if (regs[0] < 7) {
        return false;
    }
    __cpuidex(regs, 1, 0);
    constexpr int required = (1 << 12) | (1 << 27) | (1 << 28);  // FMA, OSXSAVE, AVX
    if ((regs[2] & required) != required || (_xgetbv(0) & 6) != 6) {
        return false;  // OS must preserve both XMM and YMM state.
    }
    __cpuidex(regs, 7, 0);
    return (regs[1] & (1 << 5)) != 0;
#elif defined(SIMD_CE_HAS_AVX2)
    // GCC and Clang include the OS extended state checks in these predicates.
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
    return false;
#endif
}

void check_row(const float* data, std::size_t n) {
    if (!data || !n) {
        throw std::invalid_argument("expected a nonempty logit row");
    }
}

template<bool Snapshot>
detail::Partition partition_scalar(const float* data, std::size_t n, float* snapshot) noexcept {
    detail::Partition result;
    for (std::size_t i = 0; i < n; ++i) {
        const float x = data[i];
        if constexpr (Snapshot) {
            snapshot[i] = x;
        }
        result.add(x);
    }
    return result;
}

detail::Normalizer normalize(const float* data, std::size_t n, [[maybe_unused]] Backend backend,
                             float* snapshot = nullptr) {
    detail::Partition part;
#ifdef SIMD_CE_HAS_AVX2
    if (backend == Backend::AVX2) {
        part = detail::partition_avx2(data, n, snapshot);
    } else
#endif
    {
        part = snapshot ? partition_scalar<true>(data, n, snapshot)
                        : partition_scalar<false>(data, n, nullptr);
    }
    if (!std::isfinite(part.peak) || !std::isfinite(part.tail)) {
        throw std::invalid_argument("logits must be finite");
    }
    return {part.peak, std::log1p(part.tail)};
}

}  // namespace

Backend selected_backend(Backend requested) noexcept {
    static const bool supported = detect_avx2_fma();
    return supported && requested != Backend::Scalar ? Backend::AVX2 : Backend::Scalar;
}

void log_softmax_fp32(const float* logits, float* output, std::size_t n, Backend backend) {
    check_row(logits, n);
    if (!output) {
        throw std::invalid_argument("null log-softmax output");
    }
    backend = selected_backend(backend);
    const auto norm = normalize(logits, n, backend);
#ifdef SIMD_CE_HAS_AVX2
    if (backend == Backend::AVX2) {
        detail::output_avx2(logits, output, n, norm);
        return;
    }
#endif
    for (std::size_t i = 0; i < n; ++i) {
        output[i] = static_cast<float>(-norm.loss(logits[i]));
    }
}

double cross_entropy_token(const float* logits, std::size_t n, std::int64_t target,
                           std::optional<std::int64_t> ignore_index, Backend backend) {
    if (ignore_index == target) {
        return 0;
    }
    check_row(logits, n);
    if (target < 0 || static_cast<std::uint64_t>(target) >= n) {
        throw std::out_of_range("target outside vocabulary");
    }
    return normalize(logits, n, selected_backend(backend)).loss(logits[target]);
}

void PplAccumulator::add_nll(double nll, std::uint64_t bytes) {
    if (!std::isfinite(nll) || nll < 0) {
        throw std::invalid_argument("NLL must be finite and nonnegative");
    }
    constexpr auto limit = std::numeric_limits<std::uint64_t>::max();
    if (tokens_ == limit || bytes > limit - bytes_) {
        throw std::overflow_error("PPL accumulator overflow");
    }
    // Neumaier compensation retains small losses following a very large one.
    const double next = sum_ + nll;
    const double residual = sum_ >= nll ? (sum_ - next) + nll : (nll - next) + sum_;
    const double correction = correction_ + residual;
    if (!std::isfinite(next + correction)) {
        throw std::overflow_error("NLL sum overflow");
    }
    correction_ = correction;
    sum_ = next;
    ++tokens_;
    bytes_ += bytes;
}

bool PplAccumulator::add_token(const float* logits, std::size_t n, std::int64_t target,
                               std::uint64_t bytes, std::optional<std::int64_t> ignore_index,
                               Backend backend) {
    if (ignore_index == target) {
        return false;
    }
    add_nll(cross_entropy_token(logits, n, target, std::nullopt, backend), bytes);
    return true;
}

double PplAccumulator::mean_nll() const noexcept {
    return tokens_ ? total_nll() / static_cast<double>(tokens_)
                   : std::numeric_limits<double>::quiet_NaN();
}

double PplAccumulator::perplexity() const noexcept {
    return std::exp(mean_nll());
}

double PplAccumulator::bits_per_byte() const noexcept {
    return bytes_ ? (total_nll() / static_cast<double>(bytes_)) / std::numbers::ln2
                  : std::numeric_limits<double>::quiet_NaN();
}

void detail::Totals::add(float x, float y, std::size_t i, Normalizer p, Normalizer q) noexcept {
    ref.add(x, i);
    cand.add(y, i);
    const double dx = x, dy = y;
    const double diff = dx - dy;
    max_diff = std::max(max_diff, std::abs(diff));
    squared += diff * diff;
    dot += dx * dy;
    xx += dx * dx;
    yy += dy * dy;

    const double lp = -p.loss(dx), lq = -q.loss(dy);
    const double gap = std::abs(lp - lq);
    if (gap == 0) {
        return;
    }
    // Add q-p to each forward KL term (zero in total). For h=max(p,q)
    // and z=1-exp(-gap), the two nonnegative terms are h*b and h*c.
    const double h = std::exp(std::max(lp, lq));
    const double z = -std::expm1(-gap);
    double b, c, mix;
    if (gap < 0.001) {
        // b = gap - z. Expand the quadratic remainder before subtracting.
        const double remainder = 1.0 / 24 + gap * (-1.0 / 120 + gap / 720);
        b = gap * gap * (0.5 + gap * (-1.0 / 6 + gap * remainder));
        c = gap * z - b;
        const double w = z / (4 - z);
        mix = z * (w - (1 - w) * w * w * (1.0 / 3 + w * w / 5));
    } else {
        b = gap - z;
        c = z - gap * (1 - z);
        mix = z + (2 - z) * std::log1p(-0.5 * z);
    }
    forward += h * (lp > lq ? b : c);
    reverse += h * (lp > lq ? c : b);
    js += 0.5 * h * (c - mix);
}

LogitMetrics detail::Totals::finish(std::size_t n) const noexcept {
    const auto k = std::min<std::size_t>(5, n);
    unsigned overlap = 0;
    for (std::size_t i = 0; i < k; ++i) {
        for (std::size_t j = 0; j < k; ++j) {
            overlap += ref.ids[i] == cand.ids[j];
        }
    }
    // Two zero vectors agree. A single zero vector has no alignment.
    const double cosine = xx == 0 || yy == 0 ? static_cast<double>(xx == yy)
        : std::clamp(dot / (std::sqrt(xx) * std::sqrt(yy)), -1.0, 1.0);
    return {forward, reverse, std::clamp(js, 0.0, std::numbers::ln2),
            max_diff, std::sqrt(squared / static_cast<double>(n)), cosine,
            ref.ids[0] == cand.ids[0], overlap / static_cast<double>(k)};
}

LogitMetrics compare_logit_distributions(const float* x, const float* y, std::size_t n,
                                        Backend backend, std::span<float> scratch) {
    check_row(x, n);
    check_row(y, n);
    if (!scratch.empty() && scratch.size() / 2 < n) {
        throw std::invalid_argument("scratch needs two vocabulary rows");
    }
    backend = selected_backend(backend);
    float* sx = scratch.empty() ? nullptr : scratch.data();
    float* sy = sx ? sx + n : nullptr;
    const auto p = normalize(x, n, backend, sx);
    const auto q = normalize(y, n, backend, sy);
    if (sx) {
        x = sx;
        y = sy;
    }
#ifdef SIMD_CE_HAS_AVX2
    if (backend == Backend::AVX2) {
        return detail::compare_avx2(x, y, n, p, q);
    }
#endif
    detail::Totals totals;
    for (std::size_t i = 0; i < n; ++i) {
        totals.add(x[i], y[i], i, p, q);
    }
    return totals.finish(n);
}

}  // namespace simd_ce
