#pragma once

#include <bit>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace simd_act {

static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

struct bf16 {
    std::uint16_t bits{};

    constexpr bf16() = default;
    constexpr explicit bf16(float x) noexcept {
        const auto u = std::bit_cast<std::uint32_t>(x);
        // Quiet NaNs before rounding so even a low-payload NaN stays a NaN.
        if ((u & 0x7fffffffu) > 0x7f800000u)
            bits = static_cast<std::uint16_t>((u >> 16) | 0x40u);
        else
            bits = static_cast<std::uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
    }
    static constexpr bf16 from_bits(std::uint16_t raw) noexcept {
        bf16 value;
        value.bits = raw;
        return value;
    }
    constexpr explicit operator float() const noexcept {
        return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16);
    }
};
static_assert(sizeof(bf16) == 2);

enum class Backend { Auto, Scalar, AVX2 };

// A request for an unavailable AVX2 backend safely resolves to Scalar.
[[nodiscard]] Backend resolve(Backend requested = Backend::Auto) noexcept;
[[nodiscard]] bool available(Backend requested) noexcept;

template<class T>
concept Element = std::same_as<T, float> || std::same_as<T, bf16>;

namespace detail {
enum class Op { Silu, Erf, Tanh, Quick, Relu2 };
enum class Layout { Unary, Split, Pairs };
template<Element T>
void run(Op, Layout, const T*, const T*, T*, std::size_t, Backend) noexcept;
} // namespace detail

// n counts outputs. Input and output may be identical, or disjoint.
template<Element T>
inline void silu(const T* x, T* out, std::size_t n, Backend b = Backend::Auto) noexcept {
    detail::run<T>(detail::Op::Silu, detail::Layout::Unary, x, nullptr, out, n, b);
}
template<Element T>
inline void gelu_erf(const T* x, T* out, std::size_t n, Backend b = Backend::Auto) noexcept {
    detail::run<T>(detail::Op::Erf, detail::Layout::Unary, x, nullptr, out, n, b);
}
template<Element T>
inline void gelu_tanh(const T* x, T* out, std::size_t n, Backend b = Backend::Auto) noexcept {
    detail::run<T>(detail::Op::Tanh, detail::Layout::Unary, x, nullptr, out, n, b);
}
template<Element T>
inline void quick_gelu(const T* x, T* out, std::size_t n, Backend b = Backend::Auto) noexcept {
    detail::run<T>(detail::Op::Quick, detail::Layout::Unary, x, nullptr, out, n, b);
}
template<Element T>
inline void relu_squared(const T* x, T* out, std::size_t n, Backend b = Backend::Auto) noexcept {
    detail::run<T>(detail::Op::Relu2, detail::Layout::Unary, x, nullptr, out, n, b);
}

template<Element T>
inline void silu(T* x, std::size_t n, Backend b = Backend::Auto) noexcept { silu(x, x, n, b); }
template<Element T>
inline void gelu_erf(T* x, std::size_t n, Backend b = Backend::Auto) noexcept { gelu_erf(x, x, n, b); }
template<Element T>
inline void gelu_tanh(T* x, std::size_t n, Backend b = Backend::Auto) noexcept { gelu_tanh(x, x, n, b); }
template<Element T>
inline void quick_gelu(T* x, std::size_t n, Backend b = Backend::Auto) noexcept { quick_gelu(x, x, n, b); }
template<Element T>
inline void relu_squared(T* x, std::size_t n, Backend b = Backend::Auto) noexcept { relu_squared(x, x, n, b); }

// Fused operations evaluate activation(gate) * up with one final output store.
template<Element T>
inline void swiglu(const T* gate, const T* up, T* out, std::size_t n, Backend b = Backend::Auto) noexcept {
    detail::run(detail::Op::Silu, detail::Layout::Split, gate, up, out, n, b);
}
template<Element T>
inline void geglu_erf(const T* gate, const T* up, T* out, std::size_t n, Backend b = Backend::Auto) noexcept {
    detail::run(detail::Op::Erf, detail::Layout::Split, gate, up, out, n, b);
}
template<Element T>
inline void geglu_tanh(const T* gate, const T* up, T* out, std::size_t n, Backend b = Backend::Auto) noexcept {
    detail::run(detail::Op::Tanh, detail::Layout::Split, gate, up, out, n, b);
}

// pairs = [gate0, up0, gate1, up1, ...] has 2*n elements.
template<Element T>
inline void swiglu_interleaved(const T* pairs, T* out, std::size_t n, Backend b = Backend::Auto) noexcept {
    detail::run<T>(detail::Op::Silu, detail::Layout::Pairs, pairs, nullptr, out, n, b);
}
template<Element T>
inline void geglu_erf_interleaved(const T* pairs, T* out, std::size_t n, Backend b = Backend::Auto) noexcept {
    detail::run<T>(detail::Op::Erf, detail::Layout::Pairs, pairs, nullptr, out, n, b);
}
template<Element T>
inline void geglu_tanh_interleaved(const T* pairs, T* out, std::size_t n, Backend b = Backend::Auto) noexcept {
    detail::run<T>(detail::Op::Tanh, detail::Layout::Pairs, pairs, nullptr, out, n, b);
}

} // namespace simd_act
