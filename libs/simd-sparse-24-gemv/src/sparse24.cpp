// SPDX-License-Identifier: MIT
#include "detail.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <type_traits>

#if defined(SPARSE24_WITH_AVX2) && defined(_MSC_VER)
#include <intrin.h>
#endif

namespace sparse24 {
using std::size_t;
using std::span;
using std::uint8_t;
using std::uint16_t;

static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

Storage compressed_size(Shape s) noexcept {
    if (!s.rows || !s.cols || s.cols % 4 || s.rows > std::numeric_limits<size_t>::max() / s.cols)
        return {};
    const size_t count = s.rows * s.cols;
    return {count / 2, (count / 4 + 1) / 2};
}

bool avx2_available() noexcept {
#if !defined(SPARSE24_WITH_AVX2)
    return false;
#elif defined(_MSC_VER)
    static const bool supported = [] {
        int regs[4];
        __cpuid(regs, 0);
        if (regs[0] < 7) return false;
        __cpuidex(regs, 1, 0);
        constexpr int required = (1 << 12) | (1 << 27) | (1 << 28); // FMA, OSXSAVE, AVX
        if ((regs[2] & required) != required || (_xgetbv(0) & 6) != 6) return false;
        __cpuidex(regs, 7, 0);
        return (regs[1] & (1 << 5)) != 0;
    }();
    return supported;
#else
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
}

namespace detail {

// IEEE signless bit patterns sort by magnitude, without rounding FP16 or
// flushing subnormals. NaNs rank above infinity and retain their payloads.
template<class T>
static uint32_t magnitude(T value) noexcept {
    if constexpr (std::is_same_v<T, float>)
        return std::bit_cast<uint32_t>(value) & 0x7fffffffu;
    else
        return value & 0x7fffu;
}

// Each block stores [column group][retained position][row in block].
// Nibbles follow [column group][row in block], starting in the low half.
template<class T>
void compress_scalar(Shape s, const T* dense, T* w, uint8_t* meta) noexcept {
    size_t group = 0;
    for (size_t row = 0; row < s.rows; row += tile) {
        const size_t width = std::min(tile, s.rows - row);
        for (size_t k = 0; k < s.cols; k += 4) {
            for (size_t r = 0; r < width; ++r, ++group) {
                const T* p = dense + (row + r) * s.cols + k;
                unsigned a = 0, b = 1;
                if (magnitude(p[b]) > magnitude(p[a])) std::swap(a, b);
                for (unsigned i = 2; i < 4; ++i) {
                    if (magnitude(p[i]) > magnitude(p[a])) {
                        b = a;
                        a = i;
                    } else if (magnitude(p[i]) > magnitude(p[b])) {
                        b = i;
                    }
                }
                if (b < a) std::swap(a, b);
                w[r] = p[a];
                w[r + width] = p[b];
                const auto code = static_cast<uint8_t>(a | (b << 2));
                if (group % 2 == 0) meta[group / 2] = code;
                else meta[group / 2] |= static_cast<uint8_t>(code << 4);
            }
            w += 2 * width;
        }
    }
}

template<class T>
void decompress_scalar(Shape s, const T* w, const uint8_t* meta, T* dense) noexcept {
    size_t group = 0;
    for (size_t row = 0; row < s.rows; row += tile) {
        const size_t width = std::min(tile, s.rows - row);
        for (size_t k = 0; k < s.cols; k += 4) {
            for (size_t r = 0; r < width; ++r, ++group) {
                T* p = dense + (row + r) * s.cols + k;
                const auto code = nibble(meta, group);
                std::fill_n(p, 4, T{});
                p[code & 3] = w[r];
                p[code >> 2] = w[r + width];
            }
            w += 2 * width;
        }
    }
}

template void compress_scalar(Shape, const float*, float*, uint8_t*) noexcept;
template void compress_scalar(Shape, const uint16_t*, uint16_t*, uint8_t*) noexcept;
template void decompress_scalar(Shape, const float*, const uint8_t*, float*) noexcept;
template void decompress_scalar(Shape, const uint16_t*, const uint8_t*, uint16_t*) noexcept;

void gemv_scalar(Shape s, size_t m, const float* w, const uint8_t* meta,
                 const float* x, float* y, size_t first_row) noexcept {
    const size_t groups = s.cols / 4;
    for (size_t row = first_row; row < s.rows; row += tile) {
        const size_t width = std::min(tile, s.rows - row);
        for (size_t r = 0; r < width; ++r) {
            float acc[8]{};
            for (size_t g = 0; g < groups; ++g) {
                const size_t index = row * groups + g * width;
                const auto code = nibble(meta, index + r);
                const float a = w[index * 2 + r], b = w[index * 2 + width + r];
                for (size_t j = 0; j < m; ++j) {
                    const float* p = x + j * s.cols + g * 4;
                    acc[j] = std::fma(a, p[code & 3], acc[j]);
                    acc[j] = std::fma(b, p[code >> 2], acc[j]);
                }
            }
            for (size_t j = 0; j < m; ++j)
                y[j * s.rows + row + r] = acc[j] == 0 ? 0.0f : acc[j];
        }
    }
}

static Status select(Backend& backend) noexcept {
    if (backend == Backend::Auto) {
        backend = avx2_available() ? Backend::AVX2 : Backend::Scalar;
        return Status::Ok;
    }
    if (backend == Backend::Scalar || (backend == Backend::AVX2 && avx2_available()))
        return Status::Ok;
    return Status::UnsupportedBackend;
}

static bool valid(Shape s, const uint8_t* meta, [[maybe_unused]] Backend backend) noexcept {
    const size_t groups = s.rows * s.cols / 4;
    if (groups % 2) {
        const auto last = meta[groups / 2];
        if (last >= 16 || (last & 3) >= (last >> 2)) return false;
    }
#ifdef SPARSE24_WITH_AVX2
    if (backend == Backend::AVX2) return valid_pairs_avx2(meta, groups / 2);
#endif
    for (size_t i = 0; i < groups / 2; ++i)
        if (!valid_pair(meta[i])) return false;
    return true;
}

template<class T>
static Status compress(Shape s, span<const T> dense, span<T> w, span<uint8_t> meta,
                       Backend backend) noexcept {
    const Storage size = compressed_size(s);
    if (!size.weights) return Status::InvalidShape;
    if (dense.size() < size.weights * 2 || w.size() < size.weights || meta.size() < size.metadata)
        return Status::BufferTooSmall;
    if (const auto result = select(backend); result != Status::Ok) return result;
#ifdef SPARSE24_WITH_AVX2
    if (backend == Backend::AVX2)
        compress_avx2(s, dense.data(), w.data(), meta.data());
    else
#endif
        compress_scalar(s, dense.data(), w.data(), meta.data());
    return Status::Ok;
}

template<class T>
static Status decompress(Shape s, span<const T> w, span<const uint8_t> meta, span<T> dense,
                         Backend backend) noexcept {
    const Storage size = compressed_size(s);
    if (!size.weights) return Status::InvalidShape;
    if (dense.size() < size.weights * 2 || w.size() < size.weights || meta.size() < size.metadata)
        return Status::BufferTooSmall;
    if (const auto result = select(backend); result != Status::Ok) return result;
    if (!valid(s, meta.data(), backend)) return Status::InvalidMetadata;
#ifdef SPARSE24_WITH_AVX2
    if (backend == Backend::AVX2)
        decompress_avx2(s, w.data(), meta.data(), dense.data());
    else
#endif
        decompress_scalar(s, w.data(), meta.data(), dense.data());
    return Status::Ok;
}

} // namespace detail

Status compress_24_f32(Shape s, span<const float> dense, span<float> w, span<uint8_t> meta,
                       Backend backend) noexcept {
    return detail::compress(s, dense, w, meta, backend);
}

Status decompress_24_f32(Shape s, span<const float> w, span<const uint8_t> meta, span<float> dense,
                         Backend backend) noexcept {
    return detail::decompress(s, w, meta, dense, backend);
}

Status compress_24_f16(Shape s, span<const uint16_t> dense, span<uint16_t> w, span<uint8_t> meta,
                       Backend backend) noexcept {
    return detail::compress(s, dense, w, meta, backend);
}

Status decompress_24_f16(Shape s, span<const uint16_t> w, span<const uint8_t> meta,
                         span<uint16_t> dense, Backend backend) noexcept {
    return detail::decompress(s, w, meta, dense, backend);
}

Status gemv_sparse_24_f32(Shape s, size_t m, span<const float> w, span<const uint8_t> meta,
                          span<const float> x, span<float> y, Backend backend) noexcept {
    const Storage size = compressed_size(s);
    if (!size.weights || m == 0 || m > 8) return Status::InvalidShape;
    if (w.size() < size.weights || meta.size() < size.metadata ||
        x.size() / m < s.cols || y.size() / m < s.rows)
        return Status::BufferTooSmall;
    if (const auto result = detail::select(backend); result != Status::Ok) return result;
    if (!detail::valid(s, meta.data(), backend)) return Status::InvalidMetadata;
#ifdef SPARSE24_WITH_AVX2
    if (backend == Backend::AVX2)
        detail::gemv_avx2(s, m, w.data(), meta.data(), x.data(), y.data());
    else
#endif
        detail::gemv_scalar(s, m, w.data(), meta.data(), x.data(), y.data());
    return Status::Ok;
}

} // namespace sparse24
