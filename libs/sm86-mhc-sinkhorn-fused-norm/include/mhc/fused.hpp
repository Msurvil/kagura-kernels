// SPDX-License-Identifier: MIT
#pragma once

#include <bit>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace mhc {

inline constexpr int hc_count = 4;
inline constexpr int max_hidden = 5120;
inline constexpr int min_iters = 4;
inline constexpr int max_iters = 20;

// Raw storage is also the device ABI. Round to nearest, ties to even.
// Preserve the sign and high payload of NaNs, including at a truncation boundary.
struct BFloat16 {
    std::uint16_t bits{};

    constexpr BFloat16() = default;
    explicit constexpr BFloat16(float x) noexcept {
        const auto u = std::bit_cast<std::uint32_t>(x);
        if ((u & 0x7fffffffU) > 0x7f800000U) {
            bits = static_cast<std::uint16_t>(u >> 16);
            if ((bits & 0x7fU) == 0) bits |= 0x40U;
        } else {
            bits = static_cast<std::uint16_t>((u + 0x7fffU + ((u >> 16) & 1U)) >> 16);
        }
    }
    explicit constexpr operator float() const noexcept {
        return std::bit_cast<float>(std::uint32_t{bits} << 16);
    }
    constexpr bool operator==(const BFloat16&) const = default;
};
static_assert(sizeof(BFloat16) == 2 && std::is_trivially_copyable_v<BFloat16>);
static_assert(std::numeric_limits<float>::is_iec559 && sizeof(float) == 4);

struct Config {
    int m;
    int h;
    int sinkhorn_iters = 8;
    float eps = 1e-6f;

    constexpr bool valid() const noexcept {
        return m >= 1 && m <= 8 && h >= 1 && h <= max_hidden &&
               sinkhorn_iters >= min_iters && sinkhorn_iters <= max_iters &&
               eps > 0 && eps <= std::numeric_limits<float>::max();
    }
};

template<class T>
using Compute = std::conditional_t<std::is_same_v<T, double>, double, float>;

template<class R>
struct Matrix {
    R data[hc_count * hc_count]{};  // [output stream, input stream]
};

template<class R>
struct Layer {
    Matrix<R> logits;
    R alpha_pre[hc_count]{};
    R alpha_post[hc_count]{};
};

template<class T>
struct Pre {
    const T* x;                 // [M,4,H]
    const T* weight;            // [H]
    T* normalized;              // [M,H]
    Matrix<Compute<T>>* h_res;  // one matrix per layer, shared by all tokens
};

template<class T>
struct Post {
    const T* x;                       // [M,4,H]
    const T* branch_out;              // [M,H], may be the normalized output
    T* y;                             // [M,4,H], may alias x exactly
    const Matrix<Compute<T>>* h_res;
};

enum class Projection { fixed_sweeps, balanced };

// R = float or double. Balanced adds a nonnegative marginal correction
// when the requested number of sweeps leaves a significant residual.
template<class R>
Matrix<R> sinkhorn(const Matrix<R>& logits, int iters,
                   Projection mode = Projection::balanced);

// T = BFloat16, float or double. All buffers belong to the caller.
// Invalid dimensions, iteration counts, epsilon or null pointers throw
// std::invalid_argument on the host. Valid calls perform no heap allocations.
template<class T>
void mhc_sinkhorn_pre_rmsnorm(Config c, const Layer<Compute<T>>& layer, Pre<T> io);

template<class T>
void mhc_post_expand_residual(Config c, const Layer<Compute<T>>& layer, Post<T> io);

// Split reference keeps the intermediates in the compute type.
template<class T>
void split_pre(Config c, const Layer<Compute<T>>& layer, Pre<T> io,
               Compute<T>* collapsed);  // [M,H]

template<class T>
void split_post(Config c, const Layer<Compute<T>>& layer, Post<T> io,
                Compute<T>* mixed);      // [M,4,H]

}  // namespace mhc
