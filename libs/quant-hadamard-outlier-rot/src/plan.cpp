#include <qhr/hadamard.hpp>

#include "kernels.hpp"

#include <bit>
#include <cmath>
#include <limits>
#include <stdexcept>

#if defined(QHR_HAS_AVX2) && defined(_MSC_VER)
#include <intrin.h>
#endif

namespace qhr {
namespace {

std::uint64_t splitmix64(std::uint64_t& state) noexcept {
    state += 0x9e3779b97f4a7c15ULL;
    auto z = state;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

Backend select_backend(Backend request) {
    switch (request) {
    case Backend::automatic:
        return avx2_available() ? Backend::avx2 : Backend::scalar;
    case Backend::scalar:
        return Backend::scalar;
    case Backend::avx2:
        if (!avx2_available()) {
            throw std::runtime_error("AVX2 and FMA support required");
        }
        return Backend::avx2;
    }
    throw std::invalid_argument("invalid backend");
}

} // namespace

bool avx2_available() noexcept {
#ifndef QHR_HAS_AVX2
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

template<class T>
Plan<T>::Plan(std::size_t dimension, std::size_t block_size,
              std::optional<std::uint64_t> seed, Backend backend)
    : dimension_(dimension), block_size_(block_size == 0 ? dimension : block_size),
      backend_(select_backend(backend)) {
    if (dimension_ == 0 || !std::has_single_bit(block_size_) ||
        dimension_ % block_size_ != 0) {
        throw std::invalid_argument("expected a nonempty row tiled by power-of-two blocks");
    }
    if (dimension_ > static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max()) / sizeof(T)) {
        throw std::length_error("row byte count exceeds addressable range");
    }
    // The reciprocal of a power of two is exact. Round only the square root.
    scale_ = static_cast<T>(std::sqrt(1.0 / static_cast<double>(block_size_)));
    if (seed) {
        signs_.resize(dimension_);
        for (T& sign : signs_) {
            sign = (splitmix64(*seed) >> 63) ? T{-1} : T{1};
        }
    }
}

template<class T>
void Plan<T>::apply(std::span<T> row, bool inverse) const {
    if (row.size() != dimension_) {
        throw std::invalid_argument("row length does not match the plan");
    }
    const T* signs = signs_.empty() ? nullptr : signs_.data();
#ifdef QHR_HAS_AVX2
    if (backend_ == Backend::avx2) {
        detail::avx2(row.data(), dimension_, block_size_, scale_, signs, inverse);
        return;
    }
#endif
    detail::scalar(row.data(), dimension_, block_size_, scale_, signs, inverse);
}

template<class T>
void Plan<T>::forward(std::span<T> row) const {
    apply(row, false);
}

template<class T>
void Plan<T>::inverse(std::span<T> row) const {
    apply(row, true);
}

template class Plan<float>;
template class Plan<double>;

} // namespace qhr
