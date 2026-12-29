#include "kernel.hpp"
#include "vector_io.hpp"

#include <cstring>

namespace simd_act::detail {
namespace {
inline Vec splat(float x) { return _mm256_set1_ps(x); }
inline Vec add(Vec x, Vec y) { return _mm256_add_ps(x, y); }
inline Vec sub(Vec x, Vec y) { return _mm256_sub_ps(x, y); }
inline Vec mul(Vec x, Vec y) { return _mm256_mul_ps(x, y); }
inline Vec madd(Vec x, Vec y, Vec z) { return _mm256_fmadd_ps(x, y, z); }

struct Exponent {
    Vec hi, lo;
};

// Return 2^64 * exp(-(hi + lo)). The extra scale keeps the negative
// tail normal until the multiplication by |x| and the final rounding.
inline Vec scaled_exp(Exponent t) {
    const Vec k = _mm256_round_ps(mul(t.hi, splat(1.44269504089f)),
                                 _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const Vec r0 = _mm256_fmsub_ps(k, splat(0.693147182465f), t.hi);
    const Vec r = add(r0, _mm256_fmsub_ps(k, splat(-1.90465421213e-9f), t.lo));
    const auto biased = _mm256_sub_epi32(_mm256_set1_epi32(127 + 64), _mm256_cvttps_epi32(k));
    const Vec scale = _mm256_castsi256_ps(_mm256_slli_epi32(biased, 23));

    // Minimax fit on [-0.347, 0.347]. See tools/fit.cpp.
    Vec p = splat(1.9924376102e-04f);
    p = madd(p, r, splat(1.3948727865e-03f));
    p = madd(p, r, splat(8.3332480863e-03f));
    p = madd(p, r, splat(4.1666217148e-02f));
    p = madd(p, r, splat(1.6666667163e-01f));
    p = madd(p, r, splat(0.5f));
    p = madd(p, r, splat(1.0f));
    p = madd(p, r, splat(1.0f));
    return mul(scale, p);
}

template<Op op>
inline Exponent argument(Vec a) {
    if constexpr (op == Op::Silu) {
        return {a, _mm256_setzero_ps()};
    } else if constexpr (op == Op::Quick) {
        const Vec c = splat(1.702f);
        const Vec hi = mul(a, c);
        return {hi, madd(a, splat(-2.193450932e-8f), _mm256_fmsub_ps(a, c, hi))};
    } else if constexpr (op == Op::Erf) {
        const Vec half = mul(a, splat(0.5f));
        const Vec hi = mul(a, half);
        return {hi, _mm256_fmsub_ps(a, half, hi)};
    } else {
        // 2*sqrt(2/pi)*a*(1 + .044715*a^2). Keep the residuals of
        // both products and the coefficient rounding in the exponent.
        const Vec c = splat(1.595768928527832f); // multiple of 2^-20
        const Vec d = splat(0.071354813873768f);
        const Vec a2 = mul(a, a);
        const Vec p = madd(a2, d, c);
        Vec err = madd(a2, splat(2.398832466e-9f), splat(1.93077895005e-7f));
        err = madd(_mm256_fmsub_ps(a, a, a2), d, err);
        err = add(err, madd(a2, d, sub(c, p)));
        const Vec hi = mul(a, p);
        return {hi, madd(a, err, _mm256_fmsub_ps(a, p, hi))};
    }
}

// Approximate exp(a^2/2) * erfc(a/sqrt(2))/2 without subtracting from 1.
// Fit (a+2) times that function on t=4.5/(a+2)-1.25 in [-1,1].
inline Vec gaussian_factor(Vec a) {
    const Vec inv = _mm256_div_ps(splat(1), add(a, splat(2)));
    const Vec t = madd(splat(4.5f), inv, splat(-1.25f));
    Vec p = splat(-3.9234678297e-06f);
    p = madd(p, t, splat(1.7997988834e-05f));
    p = madd(p, t, splat(-9.5157101896e-06f));
    p = madd(p, t, splat(-8.8093656814e-05f));
    p = madd(p, t, splat(2.3446125851e-04f));
    p = madd(p, t, splat(-7.0416004746e-05f));
    p = madd(p, t, splat(-1.1387526756e-03f));
    p = madd(p, t, splat(2.9307194054e-03f));
    p = madd(p, t, splat(1.7959008692e-03f));
    p = madd(p, t, splat(-2.5392077863e-02f));
    p = madd(p, t, splat(1.3124442659e-02f));
    p = madd(p, t, splat(2.9906335473e-01f));
    p = madd(p, t, splat(7.0953589678e-01f));
    return mul(p, inv);
}

template<Op op>
inline Vec activate(Vec x) {
    if constexpr (op == Op::Relu2) {
        const Vec pos = _mm256_max_ps(_mm256_setzero_ps(), x);
        return mul(pos, pos);
    } else {
        // At each cutoff the smaller branch already rounds to zero.
        // The largest exponent argument is < 128, safe for scaled_exp.
        constexpr float limit = op == Op::Silu ? 120.0f : op == Op::Quick ? 72.0f :
                                op == Op::Tanh ? 11.5f : 15.5f;
        const Vec sign = splat(-0.0f);
        const Vec a = _mm256_min_ps(splat(limit), _mm256_andnot_ps(sign, x));
        const Vec e = scaled_exp(argument<op>(a));
        const Vec unscale = splat(0x1p-64f);
        Vec weight;
        if constexpr (op == Op::Erf)
            weight = mul(e, gaussian_factor(a));
        else
            weight = _mm256_div_ps(e, madd(e, unscale, splat(1)));
        const Vec small = mul(mul(a, weight), unscale);
        // f(-a) = -small, f(a) = a-small. Below 2*FLT_MIN return
        // the rounded half directly to handle odd subnormals and -0.
        const Vec signed_small = _mm256_or_ps(small, _mm256_and_ps(x, sign));
        return _mm256_blendv_ps(signed_small, sub(x, small),
                                _mm256_cmp_ps(x, splat(0x1p-125f), _CMP_GE_OQ));
    }
}

struct Gates { Vec gate, up; };

inline Gates deinterleave(const float* input) {
    const Vec lo = load(input), hi = load(input + 8);
    const auto reorder = [](Vec x) {
        return _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(x), 0xd8));
    };
    return {reorder(_mm256_shuffle_ps(lo, hi, _MM_SHUFFLE(2, 0, 2, 0))),
            reorder(_mm256_shuffle_ps(lo, hi, _MM_SHUFFLE(3, 1, 3, 1)))};
}
inline Gates deinterleave(const bf16* input) {
    const auto pairs = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(input));
    return {_mm256_castsi256_ps(_mm256_slli_epi32(pairs, 16)),
            _mm256_castsi256_ps(_mm256_and_si256(pairs, _mm256_set1_epi32(-65536)))};
}

template<Op op, Layout layout, Element T>
inline void block(const T* x, const T* up, T* out) {
    if constexpr (layout == Layout::Pairs) {
        const auto values = deinterleave(x);
        store(out, mul(activate<op>(values.gate), values.up));
    } else {
        Vec result = activate<op>(load(x));
        if constexpr (layout == Layout::Split) result = mul(result, load(up));
        store(out, result);
    }
}

template<Op op, Layout layout, Element T>
void evaluate(const T* x, const T* up, T* out, std::size_t n) {
    constexpr int stride = layout == Layout::Pairs ? 2 : 1;
    for (; n >= 8; n -= 8) {
        block<op, layout>(x, up, out);
        x += 8 * stride;
        if constexpr (layout == Layout::Split) up += 8;
        out += 8;
    }
    if (n != 0) {
        // Run exactly the same arithmetic for a partial vector without
        // reading or writing even one element past a caller's allocation.
        T last[8 * stride]{}, other[8]{}, result[8];
        std::memcpy(last, x, n * stride * sizeof(T));
        if constexpr (layout == Layout::Split) std::memcpy(other, up, n * sizeof(T));
        block<op, layout>(last, other, result);
        std::memcpy(out, result, n * sizeof(T));
    }
}
} // namespace

template<Element T>
void avx2(Op op, Layout layout, const T* x, const T* up, T* out, std::size_t n) noexcept {
    select(op, layout, [=]<Op fn, Layout form> {
        evaluate<fn, form>(x, up, out, n);
    });
}

template void avx2<float>(Op, Layout, const float*, const float*, float*, std::size_t) noexcept;
template void avx2<bf16>(Op, Layout, const bf16*, const bf16*, bf16*, std::size_t) noexcept;
} // namespace simd_act::detail
