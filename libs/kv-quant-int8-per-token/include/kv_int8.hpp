// SPDX-License-Identifier: MIT
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace kv_int8 {

enum class Backend { Auto, Scalar, AVX2, AVXVNNI };

// Unsupported requests fall back to the fastest supported backend.
// AVXVNNI uses AVX2 + FMA for all floating-point operations.
Backend best_backend() noexcept;
bool is_supported(Backend backend) noexcept;

template<std::size_t D>
inline constexpr bool valid_dim = D == 64 || D == 128 || D == 192 || D == 256;

// Each record describes one K or V vector at one (token, head) pair.
template<std::size_t D>
struct Sym {
    static_assert(valid_dim<D>);
    static constexpr std::size_t dim = D;
    float scale;
    std::int8_t data[D];
};

template<std::size_t D>
struct Asym {
    static_assert(valid_dim<D>);
    static constexpr std::size_t dim = D;
    float scale;
    float zero_point;  // additive offset in the original units
    std::uint8_t data[D];
};

namespace detail {
template<class Row>
struct Kernels {
    void (*pack)(const float*, Row&) noexcept;
    void (*unpack)(const Row&, float*) noexcept;
    float (*dot)(const float*, const Row&) noexcept;
    void (*accum)(float*, float, const Row&) noexcept;
    void (*decode)(const float*, const Row*, const Row*, std::size_t, float*, float) noexcept;
};

template<class Row>
const Kernels<Row>& kernels(Backend) noexcept;

int dot_signed(const std::int8_t*, const std::int8_t*, std::size_t, Backend) noexcept;
} // namespace detail

// Float buffers have D elements. Inputs and outputs must not overlap.
template<std::size_t D>
void pack_kv_int8_sym(const float* x, Sym<D>& dst, Backend b = Backend::Auto) noexcept {
    detail::kernels<Sym<D>>(b).pack(x, dst);
}

template<std::size_t D>
void pack_kv_int8_asym(const float* x, Asym<D>& dst, Backend b = Backend::Auto) noexcept {
    detail::kernels<Asym<D>>(b).pack(x, dst);
}

template<std::size_t D>
void unpack_kv_int8_sym(const Sym<D>& src, float* out, Backend b = Backend::Auto) noexcept {
    detail::kernels<Sym<D>>(b).unpack(src, out);
}

template<std::size_t D>
void unpack_kv_int8_asym(const Asym<D>& src, float* out, Backend b = Backend::Auto) noexcept {
    detail::kernels<Asym<D>>(b).unpack(src, out);
}

template<std::size_t D>
float dot_q_f32_k_i8_sym(const float* q, const Sym<D>& k, Backend b = Backend::Auto) noexcept {
    return detail::kernels<Sym<D>>(b).dot(q, k);
}

template<std::size_t D>
float dot_q_f32_k_i8_asym(const float* q, const Asym<D>& k, Backend b = Backend::Auto) noexcept {
    return detail::kernels<Asym<D>>(b).dot(q, k);
}

// Optional integer dot for a query explicitly packed by the caller.
template<std::size_t D>
float dot_q_i8_k_i8_sym(const Sym<D>& q, const Sym<D>& k, Backend b = Backend::Auto) noexcept {
    return static_cast<float>(detail::dot_signed(q.data, k.data, D, b)) * q.scale * k.scale;
}

template<class Row>
void accum_v_i8(float* out, float weight, const Row& v, Backend b = Backend::Auto) noexcept {
    detail::kernels<Row>(b).accum(out, weight, v);
}

// One head, contiguous arrays of count records. Overwrites out, including
// writing zeros for an empty sequence. No score array or scratch space needed.
template<class Row>
void attention_decode_i8(const float* q, const Row* keys, const Row* values,
                         std::size_t count, float* out,
                         float score_scale = 1.0f / std::sqrt(static_cast<float>(Row::dim)),
                         Backend b = Backend::Auto) noexcept {
    detail::kernels<Row>(b).decode(q, keys, values, count, out, score_scale);
}

} // namespace kv_int8
