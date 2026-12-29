// SPDX-License-Identifier: MIT
#include "kernels.hpp"

#include <bit>

#if defined(TOP64_X86)
#  if defined(_MSC_VER)
#    include <intrin.h>
#  else
#    include <cpuid.h>
#  endif
#endif

namespace top64 {
namespace {

bool detect_avx2() noexcept {
#ifdef TOP64_X86
    constexpr unsigned required = (1u << 12) | (1u << 27) | (1u << 28); // FMA, OSXSAVE, AVX
#  if defined(_MSC_VER)
    int regs[4]{};
    __cpuidex(regs, 0, 0);
    if (regs[0] < 7) return false;
    __cpuidex(regs, 1, 0);
    if ((static_cast<unsigned>(regs[2]) & required) != required) return false;
    if ((_xgetbv(0) & 6u) != 6u) return false;
    __cpuidex(regs, 7, 0);
    return (regs[1] & (1 << 5)) != 0;
#  else
    unsigned a, b, c, d;
    if (__get_cpuid_max(0, nullptr) < 7) return false;
    __cpuid_count(1, 0, a, b, c, d);
    if ((c & required) != required) return false;
    unsigned low, high;
    __asm__ volatile("xgetbv" : "=a"(low), "=d"(high) : "c"(0));
    if ((low & 6u) != 6u) return false;
    __cpuid_count(7, 0, a, b, c, d);
    return (b & (1u << 5)) != 0;
#  endif
#else
    return false;
#endif
}

float select_scalar(detail::Logits values, detail::Selection& selection) {
    float maximum = values[0];
    for (std::size_t i = 0; i < values.size(); ++i) {
        const auto value = values[i];
        if (!std::isfinite(value)) throw std::invalid_argument("nonfinite logit");
        maximum = std::max(maximum, value);
        if (i >= k) selection.offer(value, i);
    }
    return maximum;
}

double scaled_exp(double x) noexcept {
    x = std::max(detail::exp_cutoff, x);
    const double n = std::floor(std::fma(x, detail::log2e, 0.5));
    const double r = std::fma(-n, detail::ln2_lo, std::fma(-n, detail::ln2_hi, x));
    const double poly = detail::exp_polynomial(r, r*r, [](double a, double b, double c) {
        return std::fma(a, b, c);
    });
    const auto bits = static_cast<std::uint64_t>(n + detail::exp_bias) << 52;
    return poly * std::bit_cast<double>(bits);
}

struct ScalarAccumulator {
    double maximum;
    detail::Lanes lo{}, hi{};
    explicit ScalarAccumulator(double max_value) : maximum(max_value) {}
    void add(const float* values) noexcept {
        for (std::size_t i = 0; i < 4; ++i) {
            lo[i] += scaled_exp(values[i] - maximum);
            hi[i] += scaled_exp(values[i + 4] - maximum);
        }
    }
    double sum() const noexcept {
        return detail::reduce(lo) + detail::reduce(hi);
    }
};

detail::Products products_scalar(const float* p, const float* q, const float* aligned) {
    detail::Lanes dot{}, pp{}, qq{};
    for (std::size_t i = 0; i < k; ++i) {
        const double a = p[i], b = q[i];
        dot[i % 4] += a * aligned[i];
        pp[i % 4] += a * a;
        qq[i % 4] += b * b;
    }
    return {detail::reduce(dot), detail::reduce(pp), detail::reduce(qq)};
}

} // namespace

bool avx2_available() noexcept {
    static const bool available = detect_avx2();
    return available;
}

const detail::Kernels& detail::kernels(Backend backend) {
    static constexpr Kernels scalar{select_scalar, sum_tail<ScalarAccumulator>, products_scalar};
    if (backend == Backend::Scalar) return scalar;
    if (backend != Backend::Auto && backend != Backend::AVX2)
        throw std::invalid_argument("unknown backend");
#ifdef TOP64_X86
    if (avx2_available()) return avx2_kernels;
#endif
    if (backend == Backend::AVX2) throw std::runtime_error("AVX2 + FMA unavailable");
    return scalar;
}

TopKRecord extract_topk_record(std::span<const float> logits, std::uint32_t target_token_id,
                              Backend backend) {
    if (logits.size() < k || logits.size() > std::numeric_limits<std::uint32_t>::max()
        || target_token_id >= logits.size()) throw std::invalid_argument("invalid vocabulary or target");
    const auto& ops = detail::kernels(backend);
    detail::Selection selection;
    for (std::uint32_t i = 0; i < k; ++i) {
        if (!std::isfinite(logits[i])) throw std::invalid_argument("nonfinite logit");
        selection.heap[i] = {logits[i], i};
    }
    auto& heap = selection.heap;
    std::make_heap(heap.begin(), heap.end(), detail::better);
    const double maximum = ops.select(logits, selection);
    std::sort_heap(heap.begin(), heap.end(), detail::better);

    TopKRecord record;
    record.target_token_id = target_token_id;
    record.target_logit = logits[target_token_id];
    double rest = 0;
    for (std::size_t i = 0; i < k; ++i) {
        record.ids[i] = heap[i].id;
        record.logits[i] = heap[i].value;
        if (i != 0) rest += std::exp(heap[i].value - maximum);
    }
    auto sorted = record.ids;
    std::sort(sorted.begin(), sorted.end());
    const double tail = ops.tail(logits, sorted, maximum);
    record.log_sum_exp = maximum + std::log1p(rest + tail);
    record.tail_prob = tail / (1.0 + (rest + tail));
    return record;
}

} // namespace top64
