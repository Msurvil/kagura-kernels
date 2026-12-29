#include "detail.hpp"

#include <algorithm>
#include <type_traits>

#if defined(VNNI_AVX2) && defined(_MSC_VER)
#include <intrin.h>
#endif

namespace vnni {
namespace {

bool detect_avx2_fma() noexcept {
#if !defined(VNNI_AVX2)
    return false;
#elif defined(_MSC_VER)
    int regs[4]{};
    __cpuid(regs, 0);
    if (regs[0] < 7) {
        return false;
    }
    __cpuidex(regs, 1, 0);
    constexpr int required = (1 << 12) | (1 << 27) | (1 << 28); // FMA, OSXSAVE, AVX
    if ((regs[2] & required) != required || (_xgetbv(0) & 6) != 6) {
        return false;
    }
    __cpuidex(regs, 7, 0);
    return (regs[1] & (1 << 5)) != 0;
#else
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
}

template<class T, class Out>
void scalar_gemv(shape d, const bf16* w, const T* x, Out* y) noexcept {
    for (std::size_t t = 0; t < d.tokens; ++t) {
        for (std::size_t r = 0; r < d.rows; ++r) {
            const auto sum = detail::scalar_dot(w + r * d.k, x + t * d.k, d.k);
            y[t * d.rows + r] = static_cast<Out>(sum);
        }
    }
}

template<class T>
void compute(shape d, const bf16* w, const T* x, float* y, kernel impl) noexcept {
#if defined(VNNI_AVX2)
    if (impl != kernel::scalar_fp64 && has_avx2_fma()) {
        detail::run_avx2(d, w, x, y, impl);
        return;
    }
#else
    (void)impl;
#endif
    scalar_gemv(d, w, x, y);
}

template<class T>
float compute_dot(const bf16* w, const T* x, std::size_t k, kernel impl) noexcept {
    float result = 0;
    if (k != 0) {
        compute({1, k, 1}, w, x, &result, impl);
    }
    return result;
}

template<class T, class Out>
bool checked_gemv(shape d, std::span<const bf16> w, std::span<const T> x,
                  std::span<Out> y, kernel impl) noexcept {
    if (d.tokens == 0 || d.tokens > 8 || impl < kernel::scalar_fp64 ||
        impl > kernel::unroll8_4row) {
        return false;
    }
    if (d.rows == 0) {
        return true;
    }
    // Compare by division so even impossible shapes cannot wrap a size.
    if (d.rows > y.size() / d.tokens || d.k > w.size() / d.rows ||
        d.k > x.size() / d.tokens) {
        return false;
    }
    if (d.k == 0) {
        std::fill_n(y.data(), d.rows * d.tokens, Out{});
    } else if constexpr (std::is_same_v<Out, double>) {
        scalar_gemv(d, w.data(), x.data(), y.data());
    } else {
        compute(d, w.data(), x.data(), y.data(), impl);
    }
    return true;
}

} // namespace

bool has_avx2_fma() noexcept {
    static const bool available = detect_avx2_fma();
    return available;
}

double dot_reference(const bf16* w, const float* x, std::size_t k) noexcept {
    return detail::scalar_dot(w, x, k);
}

double dot_reference(const bf16* w, const bf16* x, std::size_t k) noexcept {
    return detail::scalar_dot(w, x, k);
}

float dot(const bf16* w, const float* x, std::size_t k, kernel impl) noexcept {
    return compute_dot(w, x, k, impl);
}

float dot(const bf16* w, const bf16* x, std::size_t k, kernel impl) noexcept {
    return compute_dot(w, x, k, impl);
}

bool gemv_reference(shape d, std::span<const bf16> w, std::span<const float> x,
                    std::span<double> y) noexcept {
    return checked_gemv(d, w, x, y, kernel::scalar_fp64);
}

bool gemv_reference(shape d, std::span<const bf16> w, std::span<const bf16> x,
                    std::span<double> y) noexcept {
    return checked_gemv(d, w, x, y, kernel::scalar_fp64);
}

bool gemv(shape d, std::span<const bf16> w, std::span<const float> x,
          std::span<float> y, kernel impl) noexcept {
    return checked_gemv(d, w, x, y, impl);
}

bool gemv(shape d, std::span<const bf16> w, std::span<const bf16> x,
          std::span<float> y, kernel impl) noexcept {
    return checked_gemv(d, w, x, y, impl);
}

} // namespace vnni
