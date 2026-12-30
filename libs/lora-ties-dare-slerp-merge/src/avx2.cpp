#include "kernels.hpp"

#include <cmath>
#include <immintrin.h>

namespace lora::detail {
namespace {

template<class T> struct Lane;

template<> struct Lane<float> {
    using V = __m256;
    static V load(const float* p) { return _mm256_loadu_ps(p); }
    static void store(float* p, V v) { _mm256_storeu_ps(p, v); }
    static V splat(float x) { return _mm256_set1_ps(x); }
    static V mul(V x, V y) { return _mm256_mul_ps(x, y); }
    static V add(V x, V y) { return _mm256_add_ps(x, y); }
    static V madd(V x, V y, V z) { return _mm256_fmadd_ps(x, y, z); }
    static V positive(V x, V y) {
        return _mm256_and_ps(_mm256_cmp_ps(x, splat(0), _CMP_GT_OQ), y);
    }
    static V negative(V x, V y) {
        return _mm256_and_ps(_mm256_cmp_ps(x, splat(0), _CMP_LT_OQ), y);
    }
};

template<> struct Lane<double> {
    using V = __m256d;
    static V load(const double* p) { return _mm256_loadu_pd(p); }
    static void store(double* p, V v) { _mm256_storeu_pd(p, v); }
    static V splat(double x) { return _mm256_set1_pd(x); }
    static V mul(V x, V y) { return _mm256_mul_pd(x, y); }
    static V add(V x, V y) { return _mm256_add_pd(x, y); }
    static V madd(V x, V y, V z) { return _mm256_fmadd_pd(x, y, z); }
    static V positive(V x, V y) {
        return _mm256_and_pd(_mm256_cmp_pd(x, splat(0), _CMP_GT_OQ), y);
    }
    static V negative(V x, V y) {
        return _mm256_and_pd(_mm256_cmp_pd(x, splat(0), _CMP_LT_OQ), y);
    }
};

template<Real T>
__m256d load_four(const T* p) {
    if constexpr (std::same_as<T, float>) return _mm256_cvtps_pd(_mm_loadu_ps(p));
    else return _mm256_loadu_pd(p);
}

template<Real T>
double dot(const T* x, const T* y, size_t n) {
    __m256d a = _mm256_setzero_pd(), b = a;
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        a = _mm256_fmadd_pd(load_four(x + i), load_four(y + i), a);
        b = _mm256_fmadd_pd(load_four(x + i + 4), load_four(y + i + 4), b);
    }
    double lanes[4];
    _mm256_storeu_pd(lanes, _mm256_add_pd(a, b));
    double sum = (lanes[0] + lanes[2]) + (lanes[1] + lanes[3]);
    for (; i < n; ++i) sum += double(x[i]) * y[i];
    return sum;
}

} // namespace

template<Real T>
const Kernels<T>& vector_kernels() {
    using L = Lane<T>;
    constexpr size_t width = 32 / sizeof(T);
    static const Kernels<T> functions{
        [](T* y, const T* x, T a, size_t n) {
            size_t i = 0;
            const auto f = L::splat(a);
            for (; i + width <= n; i += width)
                L::store(y + i, L::madd(f, L::load(x + i), L::load(y + i)));
            for (; i < n; ++i) y[i] = std::fma(a, x[i], y[i]);
        },
        [](T* y, T a, size_t n) {
            size_t i = 0;
            for (; i + width <= n; i += width)
                L::store(y + i, L::mul(L::load(y + i), L::splat(a)));
            for (; i < n; ++i) y[i] *= a;
        },
        [](T* y, const T* x, T a, T b, size_t n) {
            size_t i = 0;
            for (; i + width <= n; i += width)
                L::store(y + i, L::madd(L::splat(b), L::load(x + i),
                                         L::mul(L::splat(a), L::load(y + i))));
            for (; i < n; ++i) y[i] = std::fma(b, x[i], a * y[i]);
        },
        dot<T>,
        [](const T* x, T* positive, T* negative, T* up, T* down, size_t n) {
            size_t i = 0;
            const auto one = L::splat(1);
            for (; i + width <= n; i += width) {
                const auto v = L::load(x + i);
                L::store(positive + i, L::add(L::load(positive + i), L::positive(v, v)));
                L::store(negative + i, L::add(L::load(negative + i), L::negative(v, v)));
                L::store(up + i, L::add(L::load(up + i), L::positive(v, one)));
                L::store(down + i, L::add(L::load(down + i), L::negative(v, one)));
            }
            for (; i < n; ++i) {
                if (x[i] > 0) { positive[i] += x[i]; ++up[i]; }
                if (x[i] < 0) { negative[i] += x[i]; ++down[i]; }
            }
        },
        [](T* a, T* b, T c, T s, size_t n) {
            size_t i = 0;
            const auto cs = L::splat(c), sn = L::splat(s), ns = L::splat(-s);
            for (; i + width <= n; i += width) {
                const auto u = L::load(a + i), v = L::load(b + i);
                L::store(a + i, L::madd(sn, v, L::mul(cs, u)));
                L::store(b + i, L::madd(ns, u, L::mul(cs, v)));
            }
            for (; i < n; ++i) {
                const T u = a[i], v = b[i];
                a[i] = std::fma(s, v, c * u);
                b[i] = std::fma(-s, u, c * v);
            }
        }
    };
    return functions;
}

template const Kernels<float>& vector_kernels<float>();
template const Kernels<double>& vector_kernels<double>();

} // namespace lora::detail
