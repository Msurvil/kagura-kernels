#include "vector_io.hpp"

// The same vector width and conversion code as the fused kernel.
// All benchmark sizes are multiples of eight.
template<simd_act::Element T>
void multiply_avx2(const T* x, const T* up, T* out, std::size_t n) {
    using namespace simd_act::detail;
    for (std::size_t i = 0; i < n; i += 8)
        store(out + i, _mm256_mul_ps(load(x + i), load(up + i)));
}
template void multiply_avx2<float>(const float*, const float*, float*, std::size_t);
template void multiply_avx2<simd_act::bf16>(const simd_act::bf16*, const simd_act::bf16*,
                                            simd_act::bf16*, std::size_t);
