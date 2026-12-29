#include "avx2.hpp"

#include <immintrin.h>

namespace l2prefetch::detail {
namespace {

template<Hint H>
inline void prefetch(const std::byte* address) noexcept {
    const auto* p = reinterpret_cast<const char*>(address);
    if constexpr (H == Hint::t0) {
        _mm_prefetch(p, _MM_HINT_T0);
    } else if constexpr (H == Hint::t1) {
        _mm_prefetch(p, _MM_HINT_T1);
    } else if constexpr (H == Hint::nta) {
        _mm_prefetch(p, _MM_HINT_NTA);
    }
}

inline __m256i byte_sums(const std::byte* p) noexcept {
    const auto v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    return _mm256_sad_epu8(v, _mm256_setzero_si256());
}

template<Hint H>
std::uint64_t accumulate(std::span<const std::byte> data, std::size_t lead) noexcept {
    const auto* p = data.data();
    const auto size = data.size();
    std::size_t i = 0;
    auto a = _mm256_setzero_si256();
    auto b = a;
    auto c = a;
    auto d = a;

    // Contiguous blocks let a vector straddle block boundaries. Advance one
    // hint per 64 bytes, retaining the same intra-block position at the target.
    const auto limit = size > lead ? size - lead : 0;
    while (limit - i >= 128) {
        if constexpr (H != Hint::none) {
            prefetch<H>(p + i + lead);
            prefetch<H>(p + i + lead + 64);
        }
        a = _mm256_add_epi64(a, byte_sums(p + i));
        b = _mm256_add_epi64(b, byte_sums(p + i + 32));
        c = _mm256_add_epi64(c, byte_sums(p + i + 64));
        d = _mm256_add_epi64(d, byte_sums(p + i + 96));
        i += 128;
    }
    // Never form an out-of-range pointer, including for speculative hints.
    if constexpr (H != Hint::none) {
        if (i < limit) {
            prefetch<H>(p + i + lead);
        }
        if (limit - i > 64) {
            prefetch<H>(p + i + lead + 64);
        }
    }
    a = _mm256_add_epi64(_mm256_add_epi64(a, b), _mm256_add_epi64(c, d));
    while (size - i >= 32) {
        a = _mm256_add_epi64(a, byte_sums(p + i));
        i += 32;
    }
    alignas(32) std::uint64_t lanes[4];
    _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), a);
    auto sum = lanes[0] + lanes[1] + lanes[2] + lanes[3];
    for (; i < size; ++i) {
        sum += std::to_integer<unsigned>(p[i]);
    }
    return sum;
}

template<std::size_t BlockStride>
std::uint64_t kernel(std::span<const std::byte> data, Setting setting) noexcept {
    const auto lead = BlockStride * setting.dist_blocks;
    switch (setting.hint) {
    case Hint::t0:  return accumulate<Hint::t0>(data, lead);
    case Hint::t1:  return accumulate<Hint::t1>(data, lead);
    case Hint::nta: return accumulate<Hint::nta>(data, lead);
    case Hint::none: break;
    }
    return accumulate<Hint::none>(data, 0);
}

} // namespace

std::uint64_t stream_avx2(std::span<const std::byte> data, std::size_t stride,
                          Setting setting) noexcept {
    // The public entry point checks the stride before dispatch.
    switch (stride) {
    case 17: return kernel<17>(data, setting);
    case 50: return kernel<50>(data, setting);
    case 66: return kernel<66>(data, setting);
    case 82: return kernel<82>(data, setting);
    default: return kernel<144>(data, setting);
    }
}

} // namespace l2prefetch::detail
