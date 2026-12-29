#include "vnni_table_mxfp8_row_dequant.hpp"

#if defined(__AVX2__) || defined(_MSC_VER)
#  include <immintrin.h>
#endif

namespace vnni_table_mxfp8::detail {

// This translation unit is compiled with AVX-VNNI when the compiler supports
// it. The public dispatch still checks CPUID at runtime, so binaries remain
// safe on AVX2-only hosts.
#if defined(_MSC_VER)
#  define VNNI_NOINLINE __declspec(noinline)
#else
#  define VNNI_NOINLINE __attribute__((noinline))
#endif

VNNI_NOINLINE bool compiled_vnni_probe() noexcept {
#if defined(__AVXVNNI__) || defined(__AVX_VNNI__) || defined(_MSC_VER)
    volatile std::int32_t seed = 0;
    const __m256i value = _mm256_set1_epi32(seed);
    const __m256i result = _mm256_dpbusd_avx_epi32(value, value, value);
    alignas(32) std::int32_t lanes[8]{};
    _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), result);
    return lanes[0] == seed;
#else
    return false;
#endif
}

#undef VNNI_NOINLINE

}  // namespace vnni_table_mxfp8::detail
