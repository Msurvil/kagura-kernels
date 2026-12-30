#include <immintrin.h>
namespace kquant::detail {
namespace {
inline __m256i dot4(__m256i acc, __m256i weights, __m256i values) noexcept {
    return _mm256_dpbusd_avx_epi32(acc, weights, values);
}
} // namespace
} // namespace kquant::detail
#define KQUANT_ENTRY vnni
#include "kernel.hpp"
