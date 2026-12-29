#include "kernels.hpp"
#include "narrow_bf16.hpp"

namespace vnni::detail {

void narrow_bf16_vnni(const float* src, std::uint16_t* dst, std::size_t n) noexcept {
    narrow_bf16(src, dst, n, [](__m256i biased, __m256i x) {
        // Byte 2 holds the retained low bit. Dotting [0,0,bit,0] with
        // [0,0,1,0] adds it directly to the biased value in each dword.
        const auto unit = _mm256_set1_epi32(1 << 16);
        return _mm256_dpbusd_avx_epi32(biased, _mm256_and_si256(x, unit), unit);
    });
}

} // namespace vnni::detail
