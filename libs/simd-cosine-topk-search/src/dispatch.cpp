#include "kernels.hpp"

#if defined(SIMD_COSINE_HAS_AVX2) && defined(_MSC_VER)
#include <intrin.h>
#endif

namespace simd_cosine {
namespace {

#if defined(SIMD_COSINE_HAS_AVX2)
bool supports_avx2_fma() noexcept {
#if defined(_MSC_VER)
    int regs[4]{};
    __cpuid(regs, 0);
    if (regs[0] < 7) {
        return false;
    }
    __cpuidex(regs, 1, 0);
    constexpr int required = (1 << 27) | (1 << 28) | (1 << 12); // OSXSAVE, AVX, FMA
    if ((regs[2] & required) != required || (_xgetbv(0) & 6) != 6) {
        return false;
    }
    __cpuidex(regs, 7, 0);
    return (regs[1] & (1 << 5)) != 0;
#else
    // GCC and Clang include OS support for AVX register state in these checks.
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
}
#endif

const detail::Kernels& kernels(Backend backend) noexcept {
#if defined(SIMD_COSINE_HAS_AVX2)
    if (resolve_backend(backend) == Backend::AVX2) {
        return detail::avx2;
    }
#else
    (void)backend;
#endif
    return detail::scalar;
}

} // namespace

Backend resolve_backend(Backend requested) noexcept {
#if defined(SIMD_COSINE_HAS_AVX2)
    if (requested != Backend::Scalar) {
        static const bool supported = supports_avx2_fma();
        if (supported) {
            return Backend::AVX2;
        }
    }
#else
    (void)requested;
#endif
    return Backend::Scalar;
}

void l2_normalize_rows_f32(float* data, std::size_t rows, std::size_t d,
                           Backend backend) noexcept {
    if (rows && d) {
        kernels(backend).normalize(data, rows, d);
    }
}

void quantize_embeddings_i8(const float* data, std::size_t rows, std::size_t d,
                            std::int8_t* codes, float* scales, Backend backend) noexcept {
    if (rows && d) {
        kernels(backend).quantize(data, rows, d, codes, scales);
    }
}

std::size_t topk_cosine_search_f32(const float* database, const float* queries,
                                   std::size_t n, std::size_t q, std::size_t d,
                                   std::size_t k, Neighbor* results, Backend backend) noexcept {
    return kernels(backend).search_f32(database, nullptr, queries, nullptr, n, q, d, k, results);
}

std::size_t topk_cosine_search_i8(const std::int8_t* database, const float* db_scales,
                                  const std::int8_t* queries, const float* query_scales,
                                  std::size_t n, std::size_t q, std::size_t d,
                                  std::size_t k, Neighbor* results, Backend backend) noexcept {
    return kernels(backend).search_i8(database, db_scales, queries, query_scales,
                                       n, q, d, k, results);
}

} // namespace simd_cosine
