// SPDX-License-Identifier: MIT
#include "kernels.hpp"

#if defined(TTS_HAVE_AVX2) && defined(_MSC_VER)
#include <intrin.h>
#endif

namespace tensor_transpose_simd {

using std::ptrdiff_t;
using std::size_t;
using std::uint16_t;
using std::uint8_t;

namespace {

bool cpu_has_avx2() noexcept {
#if !defined(TTS_HAVE_AVX2)
    return false;
#elif defined(_MSC_VER)
    int regs[4]{};
    __cpuid(regs, 0);
    if (regs[0] < 7) return false;
    __cpuidex(regs, 1, 0);
    constexpr int osxsave_avx = (1 << 27) | (1 << 28);
    if ((regs[2] & osxsave_avx) != osxsave_avx || (_xgetbv(0) & 6) != 6) return false;
    __cpuidex(regs, 7, 0);
    return (regs[1] & (1 << 5)) != 0;
#else
    // GCC and Clang's CPUID runtime also checks OS support for YMM state.
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2");
#endif
}

template <Element T>
void scalar_transpose(const T* src, T* dst, size_t rows, size_t cols, size_t src_ld,
                      size_t dst_ld) noexcept {
    // Keep only four destination rows active even when ld maps them
    // all to the same cache set.
    detail::blocked<4>(src, dst, rows, cols, src_ld, dst_ld,
                       [](const T* in, T* out, size_t s, size_t d) {
                           detail::transpose_rectangle(in, out, 4, 4, s, d);
                       });
}

template <bool Pack, Element T>
void scalar_panels(const T* src, T* dst, size_t rows, size_t k, size_t ld) noexcept {
    detail::panels<Pack>(src, dst, rows, k, ld, [](const T* in, T* out, size_t step) {
        if constexpr (Pack)
            detail::transpose_rectangle(in, out, 4, 8, step, 4);
        else
            detail::transpose_rectangle(in, out, 8, 4, 4, step);
    });
}

template <Element T>
const detail::Kernels<T>& kernels(Backend requested) noexcept {
#ifdef TTS_HAVE_AVX2
    if (resolve_backend(requested) == Backend::AVX2) {
        if constexpr (std::same_as<T, float>) return detail::avx2_f32;
        if constexpr (std::same_as<T, uint16_t>) return detail::avx2_u16;
        if constexpr (std::same_as<T, uint8_t>) return detail::avx2_u8;
    }
#else
    (void)requested;
#endif
    static constexpr detail::Kernels<T> scalar{
        scalar_transpose<T>, scalar_panels<true, T>, scalar_panels<false, T>};
    return scalar;
}

using Sizes = std::span<const size_t>;
using Strides = std::span<const ptrdiff_t>;

// Axis numbers below refer to the output. A sentinel equal to rank means
// there is no corresponding unit-stride axis. Plan once for all outer slices.
template <Element T>
struct Permutation {
    Sizes shape;
    Strides src_steps, dst_steps;
    Sizes order;
    const detail::Kernels<T>& ops;
    size_t row, col;
    size_t width = 1;

    void plan() noexcept {
        const size_t rank = order.size();
        for (size_t d = 0; d < rank; ++d) {
            const size_t axis = order[d];
            if (shape[axis] == 1) continue;
            if (src_steps[axis] == 1 && dst_steps[d] == 1) {
                // A shared dense axis (e.g. D in BTHD -> BHTD) is a copy.
                row = rank;
                col = d;
                width = shape[axis];
                return;
            }
            if (src_steps[axis] == 1) col = d;
            if (dst_steps[d] == 1) row = d;
        }
        if (row != rank && col != rank &&
            src_steps[order[row]] >= static_cast<ptrdiff_t>(shape[order[col]]) &&
            dst_steps[col] >= static_cast<ptrdiff_t>(shape[order[row]])) {
            width = shape[order[col]];
        } else {
            // General strided or reversed view. Copy one element per visit.
            row = col = rank;
        }
    }

    void visit(size_t d, const T* src, T* dst) const noexcept {
        const size_t rank = order.size();
        while (d < rank && (d == row || d == col || shape[order[d]] == 1)) ++d;
        if (d == rank) {
            if (row == rank)
                std::memcpy(dst, src, width * sizeof(T));
            else
                ops.transpose(src, dst, shape[order[row]], width,
                              static_cast<size_t>(src_steps[order[row]]),
                              static_cast<size_t>(dst_steps[col]));
            return;
        }
        const size_t axis = order[d];
        for (size_t i = 0; i < shape[axis]; ++i) {
            const auto offset = static_cast<ptrdiff_t>(i);
            visit(d + 1, src + offset * src_steps[axis], dst + offset * dst_steps[d]);
        }
    }
};

} // namespace

Backend resolve_backend(Backend requested) noexcept {
    if (requested == Backend::Scalar) return Backend::Scalar;
    static const bool available = cpu_has_avx2();
    return available ? Backend::AVX2 : Backend::Scalar;
}

void transpose_f32(const float* src, float* dst, size_t rows, size_t cols, size_t src_ld,
                   size_t dst_ld, Backend backend) noexcept {
    kernels<float>(backend).transpose(src, dst, rows, cols, src_ld, dst_ld);
}

void transpose_u16(const uint16_t* src, uint16_t* dst, size_t rows, size_t cols, size_t src_ld,
                   size_t dst_ld, Backend backend) noexcept {
    kernels<uint16_t>(backend).transpose(src, dst, rows, cols, src_ld, dst_ld);
}

void transpose_u8(const uint8_t* src, uint8_t* dst, size_t rows, size_t cols, size_t src_ld,
                  size_t dst_ld, Backend backend) noexcept {
    kernels<uint8_t>(backend).transpose(src, dst, rows, cols, src_ld, dst_ld);
}

template <Element T>
bool permute_nd(const T* src, T* dst, Sizes shape, Strides src_steps, Strides dst_steps,
                Sizes order, Backend backend) noexcept {
    const size_t rank = shape.size();
    if (order.size() != rank || src_steps.size() != rank || dst_steps.size() != rank)
        return false;
    bool empty = false;
    for (size_t i = 0; i < rank; ++i) {
        if (order[i] >= rank) return false;
        for (size_t j = 0; j < i; ++j)
            if (order[j] == order[i]) return false;
        empty |= shape[i] == 0;
    }
    if (empty) return true;
    Permutation<T> op{shape, src_steps, dst_steps, order, kernels<T>(backend), rank, rank};
    op.plan();
    op.visit(0, src, dst);
    return true;
}

template <Element T>
void pack_k_tile(const T* src, T* packed, size_t rows, size_t k, size_t src_ld,
                 Backend backend) noexcept {
    kernels<T>(backend).pack(src, packed, rows, k, src_ld);
}

template <Element T>
void unpack_k_tile(const T* packed, T* dst, size_t rows, size_t k, size_t dst_ld,
                   Backend backend) noexcept {
    kernels<T>(backend).unpack(packed, dst, rows, k, dst_ld);
}

#define TTS_INSTANTIATE(T) \
    template bool permute_nd(const T*, T*, Sizes, Strides, Strides, Sizes, Backend) noexcept; \
    template void pack_k_tile(const T*, T*, size_t, size_t, size_t, Backend) noexcept; \
    template void unpack_k_tile(const T*, T*, size_t, size_t, size_t, Backend) noexcept

TTS_INSTANTIATE(float);
TTS_INSTANTIATE(uint16_t);
TTS_INSTANTIATE(uint8_t);
#undef TTS_INSTANTIATE

} // namespace tensor_transpose_simd
