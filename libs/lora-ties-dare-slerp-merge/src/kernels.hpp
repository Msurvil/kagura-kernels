#pragma once

#include <lora/merge.hpp>

namespace lora::detail {

using std::size_t;

template<Real T>
struct Kernels {
    void (*axpy)(T* y, const T* x, T a, size_t n);
    void (*scale)(T* y, T a, size_t n);
    void (*blend)(T* y, const T* x, T a, T b, size_t n);
    double (*dot)(const T* x, const T* y, size_t n);
    void (*vote)(const T* x, T* positive, T* negative, T* up, T* down, size_t n);
    void (*rotate)(T* a, T* b, T c, T s, size_t n);
};

Backend select_backend(Backend request);
template<Real T> const Kernels<T>& kernels(Backend backend);
#ifdef LORA_HAS_AVX2
template<Real T> const Kernels<T>& vector_kernels();
#endif

// Counter-based SplitMix64. Each index selects one output of the seeded stream.
inline std::uint64_t random_word(std::uint64_t seed, std::uint64_t index) {
    auto z = seed + (index + 1) * UINT64_C(0x9e3779b97f4a7c15);
    z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
    return z ^ (z >> 31);
}

} // namespace lora::detail
