// SPDX-License-Identifier: MIT
#include "kernels.hpp"

#include <immintrin.h>

namespace pos_bias::detail {
namespace {

// Evaluate tanh(z) as p/q using nine levels of the continued fraction
// z/(1 + z^2/(3 + z^2/(5 + ...))). Reduce the argument by 16, then
// double four times with (p,q) -> (2pq,p^2+q^2). Double intermediates
// allow a single rounding to float, including for large caps.
class Softcap {
    __m256d cap_, scale_;

    __m128 half(__m128 values) const noexcept {
        const __m256d x = _mm256_mul_pd(_mm256_cvtps_pd(values), scale_);
        // For |score/cap| >= 20 the result rounds to +/-cap.
        const __m256d z = _mm256_max_pd(_mm256_set1_pd(-1.25),
                            _mm256_min_pd(_mm256_set1_pd(1.25), x));
        const __m256d t = _mm256_mul_pd(z, z);
        __m256d p = _mm256_add_pd(t, _mm256_set1_pd(990));
        p = _mm256_fmadd_pd(p, t, _mm256_set1_pd(135135));
        p = _mm256_fmadd_pd(p, t, _mm256_set1_pd(4729725));
        p = _mm256_fmadd_pd(p, t, _mm256_set1_pd(34459425));
        p = _mm256_mul_pd(p, z);
        __m256d q = _mm256_fmadd_pd(_mm256_set1_pd(45), t, _mm256_set1_pd(13860));
        q = _mm256_fmadd_pd(q, t, _mm256_set1_pd(945945));
        q = _mm256_fmadd_pd(q, t, _mm256_set1_pd(16216200));
        q = _mm256_fmadd_pd(q, t, _mm256_set1_pd(34459425));
        for (int i = 0; i < 4; ++i) {
            const __m256d pq = _mm256_mul_pd(p, q);
            q = _mm256_fmadd_pd(p, p, _mm256_mul_pd(q, q));
            p = _mm256_add_pd(pq, pq);
        }
        return _mm256_cvtpd_ps(_mm256_div_pd(_mm256_mul_pd(cap_, p), q));
    }

public:
    explicit Softcap(float cap) noexcept
        : cap_(_mm256_set1_pd(cap)),
          scale_(_mm256_set1_pd(cap > 0 ? 0.0625 / cap : 0.0)) {}

    __m256 operator()(__m256 values) const noexcept {
        const __m128 lo = half(_mm256_castps256_ps128(values));
        const __m128 hi = half(_mm256_extractf128_ps(values, 1));
        return _mm256_insertf128_ps(_mm256_castps128_ps256(lo), hi, 1);
    }
};

template<bool Capped>
void alibi_rows(const Rows& rows, const float* slopes) noexcept {
    const Softcap cap(rows.cap);
    const auto start = static_cast<int32_t>(rows.query - rows.first);
    const __m256i first = _mm256_sub_epi32(_mm256_set1_epi32(start),
                                            _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
    for (size_t h = 0; h < rows.heads; ++h) {
        float* row = rows.mask_and_get(h);
        const __m256 slope = _mm256_set1_ps(slopes[h]);
        __m256i distances = first;
        size_t k = rows.first;
        for (; rows.last - k >= 8; k += 8) {
            __m256 values = _mm256_fnmadd_ps(slope, _mm256_cvtepi32_ps(distances),
                                             _mm256_loadu_ps(row + k));
            if constexpr (Capped) values = cap(values);
            _mm256_storeu_ps(row + k, values);
            distances = _mm256_sub_epi32(distances, _mm256_set1_epi32(8));
        }
        for (; k < rows.last; ++k) {
            const float value = alibi(row[k], slopes[h], rows.query - k);
            row[k] = Capped ? softcap(value, rows.cap) : value;
        }
    }
}

// Find the last integer below each logarithmic transition with the very
// same scalar rule. Repeated cutoffs are intentional for narrow ranges.
struct Cutoffs {
    static constexpr int32_t capacity = 64;
    int32_t below[capacity];

    void build(const BucketRule& rule) noexcept {
        int32_t lo = rule.exact;
        for (int32_t b = rule.exact + 1; b < rule.side; ++b) {
            int32_t hi = rule.limit;
            while (lo < hi) {
                const int32_t mid = lo + (hi - lo) / 2;
                if (rule.magnitude(mid) < b) lo = mid + 1;
                else hi = mid;
            }
            below[b - rule.exact - 1] = lo - 1;
        }
    }
};

const Cutoffs& prepare(const BucketRule& rule, Cutoffs& scratch) noexcept {
    if (rule.buckets == 32 && rule.limit == 128) {
        if (rule.bidirectional()) {
            static const Cutoffs bidi = [] {
                Cutoffs c{};
                c.build(BucketRule(true, 32, 128));
                return c;
            }();
            return bidi;
        }
        static const Cutoffs causal = [] {
            Cutoffs c{};
            c.build(BucketRule(false, 32, 128));
            return c;
        }();
        return causal;
    }
    if (rule.side - rule.exact - 1 <= Cutoffs::capacity) scratch.build(rule);
    return scratch;
}

struct AvxT5 {
    const Cutoffs& cuts;

    __m256i bucket8(const BucketRule& rule, __m256i rel) const noexcept {
        const __m256i positive = _mm256_cmpgt_epi32(rel, _mm256_setzero_si256());
        // abs(INT_MIN) is 0x80000000, so clamp with an unsigned minimum.
        __m256i d = _mm256_min_epu32(_mm256_abs_epi32(rel), _mm256_set1_epi32(rule.limit));
        if (!rule.bidirectional()) d = _mm256_andnot_si256(positive, d);
        __m256i id = _mm256_min_epi32(d, _mm256_set1_epi32(rule.exact));
        const int32_t count = rule.side - rule.exact - 1;
        if (count <= Cutoffs::capacity) {
            for (int32_t i = 0; i < count; ++i) {
                const __m256i threshold = _mm256_set1_epi32(cuts.below[i]);
                id = _mm256_sub_epi32(id, _mm256_cmpgt_epi32(d, threshold));
            }
        } else {
            // Unusually large bucket tables still need only bounded scratch.
            alignas(32) int32_t lanes[8];
            _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), d);
            for (auto& lane : lanes) lane = rule.magnitude(lane);
            id = _mm256_load_si256(reinterpret_cast<const __m256i*>(lanes));
        }
        if (rule.bidirectional())
            id = _mm256_add_epi32(id, _mm256_and_si256(positive, _mm256_set1_epi32(rule.side)));
        return id;
    }

    void indices(const BucketRule& rule, size_t key, size_t query, size_t count,
                 int32_t* ids) const noexcept {
        const int32_t start = rule.relative(key, query);
        const int32_t end = rule.relative(key + count - 1, query);
        if (start == end) {
            std::fill_n(ids, count, rule.index(start));
            return;
        }
        // Advance in signed lanes only if the whole tile fits.
        constexpr size_t imax = static_cast<size_t>(std::numeric_limits<int32_t>::max());
        const size_t last = key + count - 1;
        size_t i = 0;
        if ((key >= query || query - key <= imax) && (last <= query || last - query <= imax)) {
            const int32_t base = key < query ? -static_cast<int32_t>(query - key)
                                             : static_cast<int32_t>(key - query);
            __m256i rel = _mm256_add_epi32(_mm256_set1_epi32(base),
                                           _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
            for (; count - i >= 8; i += 8) {
                _mm256_store_si256(reinterpret_cast<__m256i*>(ids + i), bucket8(rule, rel));
                rel = _mm256_add_epi32(rel, _mm256_set1_epi32(8));
            }
        }
        for (; i < count; ++i) ids[i] = rule.index(rule.relative(key + i, query));
    }

    template<bool Capped>
    static void add_row(float* row, const float* weights, const int32_t* ids, size_t count,
                        float cap) noexcept {
        const Softcap transform(cap);
        // Buckets are monotone on each side and the two ranges are disjoint.
        const bool uniform = ids[0] == ids[count - 1];
        const __m256 constant = _mm256_set1_ps(weights[ids[0]]);
        size_t i = 0;
        for (; count - i >= 8; i += 8) {
            const __m256 bias = uniform ? constant : _mm256_i32gather_ps(
                weights, _mm256_load_si256(reinterpret_cast<const __m256i*>(ids + i)), 4);
            __m256 values = _mm256_add_ps(_mm256_loadu_ps(row + i), bias);
            if constexpr (Capped) values = transform(values);
            _mm256_storeu_ps(row + i, values);
        }
        for (; i < count; ++i) {
            const float value = row[i] + weights[ids[i]];
            row[i] = Capped ? softcap(value, cap) : value;
        }
    }

    void add(float* row, const float* weights, const int32_t* ids, size_t count,
             float cap) const noexcept {
        if (cap > 0) add_row<true>(row, weights, ids, count, cap);
        else add_row<false>(row, weights, ids, count, cap);
    }
};

} // namespace

void alibi_avx2(const Rows& rows, const float* slopes) noexcept {
    if (rows.cap > 0) alibi_rows<true>(rows, slopes);
    else alibi_rows<false>(rows, slopes);
}

void bucket8_avx2(const BucketRule& rule, const int32_t* rel, int32_t* out) noexcept {
    Cutoffs scratch;
    const AvxT5 kernel{prepare(rule, scratch)};
    const auto in = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rel));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out), kernel.bucket8(rule, in));
}

void t5_avx2(const Rows& rows, const float* weights, const BucketRule& rule) noexcept {
    Cutoffs scratch;
    t5_rows(rows, weights, rule, AvxT5{prepare(rule, scratch)});
}

} // namespace pos_bias::detail
