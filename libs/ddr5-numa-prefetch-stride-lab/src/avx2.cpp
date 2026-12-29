#include "loops.hpp"

#include <immintrin.h>

namespace ddr5::detail {
namespace {

struct Vector {
    __m256i acc = _mm256_setzero_si256();
    Checksum tail = 0;

    static __m256i load(const Word* p) noexcept {
        return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    }
    void add(__m256i v) noexcept {
        acc = _mm256_add_epi64(acc, v);
    }
    void widen(__m256i v) noexcept {
        const auto zero = _mm256_setzero_si256();
        add(_mm256_unpacklo_epi32(v, zero));
        add(_mm256_unpackhi_epi32(v, zero));
    }
    void reduce(const Word* p) noexcept {
        widen(load(p));
        widen(load(p + 8));
    }
    void dot(const Word* a, const Word* b) noexcept {
        for (int i = 0; i < 16; i += 8) {
            const auto x = load(a + i);
            const auto y = load(b + i);
            add(_mm256_mul_epu32(x, y));
            add(_mm256_mul_epu32(_mm256_srli_epi64(x, 32), _mm256_srli_epi64(y, 32)));
        }
    }
    void gather(const Word* p, __m256i offsets) noexcept {
        widen(_mm256_i32gather_epi32(reinterpret_cast<const int*>(p), offsets, 4));
    }
    void strided(const Word* p, std::size_t step) noexcept {
        const auto lanes = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        gather(p, _mm256_mullo_epi32(lanes, _mm256_set1_epi32(static_cast<int>(step))));
    }
    void indirect(const Word* p, const Word* indices) noexcept {
        static_assert(words_per_line == 16);
        gather(p, _mm256_slli_epi32(load(indices), 4));
    }
    Checksum finish() const noexcept {
        Checksum lanes[4];
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(lanes), acc);
        return tail + lanes[0] + lanes[1] + lanes[2] + lanes[3];
    }
};

} // namespace

Checksum avx2(Kernel::Operation op, Words data, Words extra, std::size_t stride,
              Prefetch choice) noexcept {
    return dispatch<Vector>(op, data, extra, stride, choice);
}

} // namespace ddr5::detail
