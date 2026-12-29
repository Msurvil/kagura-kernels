#include "detail.hpp"

#include <immintrin.h>

namespace wpk::detail {
namespace {

// Constant-size copies permit unaligned loads without typed pointer aliasing.
template<class T>
inline T load(const Byte* p) noexcept {
    T v;
    std::memcpy(&v, p, sizeof v);
    return v;
}

template<class T>
inline void store(Byte* p, T value) noexcept {
    std::memcpy(p, &value, sizeof value);
}

template<std::size_t B>
inline void move_block(const Byte* src, Byte* dst) noexcept {
    constexpr auto vectors = B / 32;
    for (std::size_t i = 0; i < vectors; ++i)
        store(dst + i * 32, load<__m256i>(src + i * 32));
    if constexpr (B % 32 != 0)
        std::memcpy(dst + vectors * 32, src + vectors * 32, B % 32);
}

template<bool Inverse, std::size_t B>
void tile(const Byte* src, Byte* dst, std::size_t stride, std::size_t rows,
          std::size_t blocks, std::size_t height) noexcept {
    std::size_t k = 0;
    if constexpr (B == 17) {
        // Two 17-byte blocks share a 32-byte interior with one byte at either end.
        // Each 128-bit lane belongs to exactly one raw row.
        if (rows % 2 == 0) {
            for (; k < blocks; ++k) {
                for (std::size_t j = 0; j < rows; j += 2) {
                    const auto raw = j * stride + k * B;
                    const auto packed = (k * height + j) * B;
                    if constexpr (Inverse) {
                        const auto pair = load<__m256i>(src + packed + 1);
                        dst[raw] = src[packed];
                        store(dst + raw + 1, _mm256_castsi256_si128(pair));
                        store(dst + raw + stride, _mm256_extracti128_si256(pair, 1));
                        dst[raw + stride + 16] = src[packed + 33];
                    } else {
                        const auto a = load<__m128i>(src + raw + 1);
                        const auto b = load<__m128i>(src + raw + stride);
                        dst[packed] = src[raw];
                        store(dst + packed + 1, _mm256_set_m128i(b, a));
                        dst[packed + 33] = src[raw + stride + 16];
                    }
                }
            }
            return;
        }
    }
    // For sub-vector blocks, transpose two adjacent rows at a time. The
    // permutations are their own inverses. Odd rows and short K use exact copies.
    if constexpr (B == 16 || B == 8) {
        constexpr std::size_t step = 32 / B;
        if (rows % 2 == 0) {
            for (; k + step <= blocks; k += step) {
                for (std::size_t j = 0; j < rows; j += 2) {
                    const auto raw = j * stride + k * B;
                    const auto packed = (k * height + j) * B;
                    const auto pitch = height * B;
                    __m256i a, b;
                    if constexpr (!Inverse) {
                        a = load<__m256i>(src + raw);
                        b = load<__m256i>(src + raw + stride);
                    } else if constexpr (B == 16) {
                        a = load<__m256i>(src + packed);
                        b = load<__m256i>(src + packed + pitch);
                    } else {
                        const auto* p = src + packed;
                        a = _mm256_set_m128i(load<__m128i>(p + 2 * pitch), load<__m128i>(p));
                        b = _mm256_set_m128i(load<__m128i>(p + 3 * pitch), load<__m128i>(p + pitch));
                    }
                    __m256i lo, hi;
                    if constexpr (B == 16) {
                        lo = _mm256_permute2x128_si256(a, b, 0x20);
                        hi = _mm256_permute2x128_si256(a, b, 0x31);
                    } else {
                        lo = _mm256_unpacklo_epi64(a, b);
                        hi = _mm256_unpackhi_epi64(a, b);
                    }
                    if constexpr (Inverse) {
                        store(dst + raw, lo);
                        store(dst + raw + stride, hi);
                    } else if constexpr (B == 16) {
                        store(dst + packed, lo);
                        store(dst + packed + pitch, hi);
                    } else {
                        auto* p = dst + packed;
                        store(p, _mm256_castsi256_si128(lo));
                        store(p + pitch, _mm256_castsi256_si128(hi));
                        store(p + 2 * pitch, _mm256_extracti128_si256(lo, 1));
                        store(p + 3 * pitch, _mm256_extracti128_si256(hi, 1));
                    }
                }
            }
        }
    }
    for (; k < blocks; ++k) {
        for (std::size_t j = 0; j < rows; ++j) {
            const auto raw = j * stride + k * B;
            const auto packed = (k * height + j) * B;
            if constexpr (Inverse) move_block<B>(src + packed, dst + raw);
            else move_block<B>(src + raw, dst + packed);
        }
    }
}

template<bool Inverse>
void run(const Layout& l, const Byte* src, Byte* dst) noexcept {
    const auto height = l.shape.row_interleave;
    const auto bytes = l.shape.block_bytes;
    visit_tiles<Inverse>(l, src, dst, [=](const Byte* in, Byte* out, std::size_t stride,
                                          std::size_t rows, std::size_t blocks) {
        switch (bytes) {
        case 8:   return tile<Inverse, 8>(in, out, stride, rows, blocks, height);
        case 16:  return tile<Inverse, 16>(in, out, stride, rows, blocks, height);
        case 17:  return tile<Inverse, 17>(in, out, stride, rows, blocks, height);
        case 32:  return tile<Inverse, 32>(in, out, stride, rows, blocks, height);
        case 34:  return tile<Inverse, 34>(in, out, stride, rows, blocks, height);
        case 50:  return tile<Inverse, 50>(in, out, stride, rows, blocks, height);
        case 64:  return tile<Inverse, 64>(in, out, stride, rows, blocks, height);
        case 66:  return tile<Inverse, 66>(in, out, stride, rows, blocks, height);
        case 82:  return tile<Inverse, 82>(in, out, stride, rows, blocks, height);
        case 128: return tile<Inverse, 128>(in, out, stride, rows, blocks, height);
        case 144: return tile<Inverse, 144>(in, out, stride, rows, blocks, height);
        default:  return copy_tile<Inverse>(in, out, stride, rows, blocks, height, bytes);
        }
    });
}

} // namespace

void interleave_avx2(const Layout& l, const Byte* src, Byte* dst, bool inverse) noexcept {
    if (inverse) run<true>(l, src, dst);
    else run<false>(l, src, dst);
}

std::uint32_t crc_avx2(std::span<const Byte> bytes) noexcept {
    std::uint32_t crc = 0xffffffffu;
    const auto* p = bytes.data();
    auto remaining = bytes.size();
#if defined(__x86_64__) || defined(_M_X64)
    while (remaining >= 8) {
        crc = static_cast<std::uint32_t>(_mm_crc32_u64(crc, load<std::uint64_t>(p)));
        p += 8;
        remaining -= 8;
    }
#else
    while (remaining >= 4) {
        crc = _mm_crc32_u32(crc, load<std::uint32_t>(p));
        p += 4;
        remaining -= 4;
    }
#endif
    for (std::size_t i = 0; i < remaining; ++i)
        crc = _mm_crc32_u8(crc, std::to_integer<unsigned char>(p[i]));
    return ~crc;
}

} // namespace wpk::detail
