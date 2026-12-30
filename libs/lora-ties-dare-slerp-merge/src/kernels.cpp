#include "kernels.hpp"

#include <cmath>
#include <stdexcept>
#if defined(LORA_HAS_AVX2) && defined(_MSC_VER)
#include <intrin.h>
#endif

namespace lora {

bool avx2_available() noexcept {
#if !defined(LORA_HAS_AVX2)
    return false;
#elif defined(_MSC_VER)
    int info[4];
    __cpuid(info, 0);
    if (info[0] < 7) return false;
    __cpuidex(info, 1, 0);
    constexpr int required = (1 << 27) | (1 << 28) | (1 << 12);
    if ((info[2] & required) != required || (_xgetbv(0) & 6) != 6) return false;
    __cpuidex(info, 7, 0);
    return (info[1] & (1 << 5)) != 0;
#else
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
}

namespace detail {

Backend select_backend(Backend request) {
    if (request == Backend::Automatic)
        return avx2_available() ? Backend::AVX2 : Backend::Scalar;
    if (request == Backend::Scalar || (request == Backend::AVX2 && avx2_available()))
        return request;
    throw std::invalid_argument("unsupported backend");
}

template<Real T>
const Kernels<T>& kernels(Backend backend) {
#ifdef LORA_HAS_AVX2
    if (backend == Backend::AVX2) return vector_kernels<T>();
#else
    (void)backend;
#endif
    static const Kernels<T> scalar{
        [](T* y, const T* x, T a, size_t n) {
            for (size_t i = 0; i < n; ++i) y[i] = std::fma(a, x[i], y[i]);
        },
        [](T* y, T a, size_t n) {
            for (size_t i = 0; i < n; ++i) y[i] *= a;
        },
        [](T* y, const T* x, T a, T b, size_t n) {
            for (size_t i = 0; i < n; ++i) y[i] = std::fma(b, x[i], a * y[i]);
        },
        [](const T* x, const T* y, size_t n) {
            double sum = 0;
            for (size_t i = 0; i < n; ++i) sum += double(x[i]) * y[i];
            return sum;
        },
        [](const T* x, T* positive, T* negative, T* up, T* down, size_t n) {
            for (size_t i = 0; i < n; ++i) {
                if (x[i] > 0) { positive[i] += x[i]; ++up[i]; }
                if (x[i] < 0) { negative[i] += x[i]; ++down[i]; }
            }
        },
        [](T* a, T* b, T c, T s, size_t n) {
            for (size_t i = 0; i < n; ++i) {
                const T u = a[i], v = b[i];
                a[i] = std::fma(s, v, c * u);
                b[i] = std::fma(-s, u, c * v);
            }
        }
    };
    return scalar;
}

template const Kernels<float>& kernels<float>(Backend);
template const Kernels<double>& kernels<double>(Backend);

} // namespace detail
} // namespace lora
