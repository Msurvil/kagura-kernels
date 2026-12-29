// SPDX-License-Identifier: MIT
#include "kernels.hpp"

#include <bit>
#if defined(POS_BIAS_HAS_AVX2) && defined(_MSC_VER)
#include <intrin.h>
#endif

namespace pos_bias {
using std::int32_t;
using std::size_t;

namespace {

bool detect_avx2() noexcept {
#if !defined(POS_BIAS_HAS_AVX2)
    return false;
#elif defined(_MSC_VER)
    int regs[4];
    __cpuid(regs, 0);
    if (regs[0] < 7) return false;
    __cpuidex(regs, 1, 0);
    constexpr int required = (1 << 12) | (1 << 27) | (1 << 28); // FMA, OSXSAVE, AVX
    if ((regs[2] & required) != required || (_xgetbv(0) & 6) != 6) return false;
    __cpuidex(regs, 7, 0);
    return (regs[1] & (1 << 5)) != 0;
#else
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
}

detail::Rows visible_rows(float* scores, size_t heads, size_t query, size_t length,
                          size_t window, bool bidirectional, float cap) noexcept {
    // Form bounds without wrapping query + window, even for SIZE_MAX.
    const size_t first = (window && query >= window)
        ? std::min(length, query - (window - 1)) : 0;
    size_t last = length;
    if (query < length) {
        if (!bidirectional) last = query + 1;
        else if (window) last = query + std::min(window, length - query);
    }
    return {scores, heads, query, length, first, last, cap};
}

struct ScalarT5 {
    void indices(const detail::BucketRule& rule, size_t key, size_t query, size_t count,
                 int32_t* ids) const noexcept {
        for (size_t i = 0; i < count; ++i)
            ids[i] = rule.index(rule.relative(key + i, query));
    }

    void add(float* row, const float* weights, const int32_t* ids, size_t count,
             float cap) const noexcept {
        for (size_t i = 0; i < count; ++i) {
            const float value = row[i] + weights[ids[i]];
            row[i] = cap > 0 ? detail::softcap(value, cap) : value;
        }
    }
};

} // namespace

bool avx2_available() noexcept {
    static const bool available = detect_avx2();
    return available;
}

void alibi_slopes(size_t n_heads, float* out_slopes) noexcept {
    if (!n_heads) return;
    const size_t base = std::bit_floor(n_heads);
    const double step = -8.0 / static_cast<double>(base);
    for (size_t h = 0; h < base; ++h)
        out_slopes[h] = static_cast<float>(std::exp2(step * static_cast<double>(h + 1)));
    // Even indices (odd exponents) of the 2*base sequence.
    for (size_t h = base; h < n_heads; ++h)
        out_slopes[h] = static_cast<float>(std::exp2(step * (static_cast<double>(h - base) + 0.5)));
}

void apply_alibi_causal_f32(float* scores, size_t n_heads, size_t q_pos,
                            size_t kv_len, const float* slopes, size_t window_size,
                            float softcap, [[maybe_unused]] Backend backend) noexcept {
    if (!n_heads || !kv_len) return;
    const auto rows = visible_rows(scores, n_heads, q_pos, kv_len, window_size, false, softcap);
#ifdef POS_BIAS_HAS_AVX2
    if (backend != Backend::Scalar && avx2_available() &&
        q_pos - rows.first <= static_cast<size_t>(std::numeric_limits<int32_t>::max()))
        return detail::alibi_avx2(rows, slopes);
#endif
    for (size_t h = 0; h < n_heads; ++h) {
        float* row = rows.mask_and_get(h);
        for (size_t k = rows.first; k < rows.last; ++k) {
            const float value = detail::alibi(row[k], slopes[h], q_pos - k);
            row[k] = softcap > 0 ? detail::softcap(value, softcap) : value;
        }
    }
}

int32_t t5_relative_position_bucket(int32_t rel_pos, bool bidirectional,
                                    int32_t num_buckets, int32_t max_distance) noexcept {
    const detail::BucketRule rule(bidirectional, num_buckets, max_distance);
    return rule.valid() ? rule.index(rel_pos) : -1;
}

void t5_relative_position_bucket8(const int32_t* rel_pos, int32_t* out,
                                  bool bidirectional, int32_t num_buckets,
                                  int32_t max_distance, [[maybe_unused]] Backend backend) noexcept {
    const detail::BucketRule rule(bidirectional, num_buckets, max_distance);
    if (!rule.valid()) {
        std::fill_n(out, 8, -1);
        return;
    }
#ifdef POS_BIAS_HAS_AVX2
    if (backend != Backend::Scalar && avx2_available())
        return detail::bucket8_avx2(rule, rel_pos, out);
#endif
    for (size_t i = 0; i < 8; ++i) out[i] = rule.index(rel_pos[i]);
}

void apply_t5_bias_f32(float* scores, size_t n_heads, size_t q_pos,
                       size_t kv_len, const float* weights, bool bidirectional,
                       int32_t num_buckets, int32_t max_distance, size_t window_size,
                       float softcap, [[maybe_unused]] Backend backend) noexcept {
    if (!n_heads || !kv_len) return;
    const detail::BucketRule rule(bidirectional, num_buckets, max_distance);
    if (!rule.valid()) return;
    const auto rows = visible_rows(scores, n_heads, q_pos, kv_len, window_size,
                                   bidirectional, softcap);
#ifdef POS_BIAS_HAS_AVX2
    if (backend != Backend::Scalar && avx2_available())
        return detail::t5_avx2(rows, weights, rule);
#endif
    detail::t5_rows(rows, weights, rule, ScalarT5{});
}

} // namespace pos_bias
