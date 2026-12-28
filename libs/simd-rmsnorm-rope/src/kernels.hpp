// SPDX-License-Identifier: MIT
#pragma once
#include "formats.hpp"

#include <cmath>
#include <cstring>

namespace simd_rmsnorm_rope::detail {

template<Element T>
struct Kernels {
    void (*norm)(const T*, T*, const T*, T*, std::size_t, std::size_t, float) noexcept;
    void (*rope)(const T*, const T*, T*, Shape, const std::int32_t*, RopeTables, Layout, float) noexcept;
};

template<Element T>
const Kernels<T>& avx2_kernels() noexcept;

namespace {

struct Scalar {
    using Vec = float;
    static constexpr std::size_t width = 1;

    static float load(const float* p) noexcept { return *p; }
    static float load(const fp16* p) noexcept { return unpack_half(p->bits); }
    static float load(const bf16* p) noexcept { return unpack_bfloat(p->bits); }
    static void store(float* p, float x) noexcept { *p = x; }
    static void store(fp16* p, float x) noexcept { p->bits = pack_half(x); }
    static void store(bf16* p, float x) noexcept { p->bits = pack_bfloat(x); }

    static float add(float a, float b) noexcept { return a + b; }
    static float mul(float a, float b) noexcept { return a * b; }
    static float splat(float x) noexcept { return x; }
    static float horizontal_sum(float x) noexcept { return x; }
    static float square_add(float x, float acc) noexcept { return x * x + acc; }

    template<Layout>
    static void rotate(float& a, float& b, const float* c, const float* s) noexcept {
        const float real = a * *c - b * *s;
        b = b * *c + a * *s;
        a = real;
    }
};

enum class Reduction { Plain, Residual, Cache };

template<class V, Reduction mode, Element T>
inline auto accumulate(const T* x, T* residual, float* cache, std::size_t i,
                       typename V::Vec sum) noexcept {
    auto value = V::load(x + i);
    if constexpr (mode == Reduction::Residual) {
        V::store(residual + i, V::add(value, V::load(residual + i)));
        value = V::load(residual + i);
    }
    if constexpr (mode == Reduction::Cache) V::store(cache + i, value);
    return V::square_add(value, sum);
}

template<class V, Reduction mode, Element T>
float inverse_rms(const T* x, T* residual, float* cache, std::size_t n, float eps) noexcept {
    // Four independent accumulators shorten the reduction dependency chain.
    constexpr auto w = V::width;
    auto a = V::splat(0), b = a, c = a, d = a;
    std::size_t i = 0;
    for (; i + 4 * w <= n; i += 4 * w) {
        a = accumulate<V, mode>(x, residual, cache, i, a);
        b = accumulate<V, mode>(x, residual, cache, i + w, b);
        c = accumulate<V, mode>(x, residual, cache, i + 2 * w, c);
        d = accumulate<V, mode>(x, residual, cache, i + 3 * w, d);
    }
    a = V::add(V::add(a, b), V::add(c, d));
    for (; i + w <= n; i += w) a = accumulate<V, mode>(x, residual, cache, i, a);
    float sum = V::horizontal_sum(a);
    for (; i < n; ++i) sum = accumulate<Scalar, mode>(x, residual, cache, i, sum);
    return 1.0f / std::sqrt(sum / static_cast<float>(n) + eps);
}

template<class V, bool normalize, Element Src, Element T>
inline auto read(const Src* x, const T* weight, typename V::Vec scale, std::size_t i) noexcept {
    auto value = V::load(x + i);
    if constexpr (normalize) value = V::mul(V::mul(value, scale), V::load(weight + i));
    return value;
}

template<class V, Element Src, Element T>
void normalize_range(const Src* x, const T* weight, T* y, float inv,
                     std::size_t i, std::size_t end) noexcept {
    const auto scale = V::splat(inv);
    for (; i + V::width <= end; i += V::width)
        V::store(y + i, read<V, true>(x, weight, scale, i));
    for (; i < end; ++i) Scalar::store(y + i, read<Scalar, true>(x, weight, inv, i));
}

template<class V, Reduction mode, Element T>
void norm_rows(const T* x, T* residual, const T* weight, T* y,
               std::size_t rows, std::size_t n, float eps) noexcept {
    for (std::size_t r = 0; r < rows; ++r) {
        const auto inv = inverse_rms<V, mode>(x, residual, nullptr, n, eps);
        const T* source = mode == Reduction::Residual ? residual : x;
        normalize_range<V>(source, weight, y, inv, 0, n);
        if constexpr (mode == Reduction::Residual) residual += n;
        x += n;
        y += n;
    }
}

template<class V, Element T>
void norm_kernel(const T* x, T* residual, const T* weight, T* y,
                 std::size_t rows, std::size_t n, float eps) noexcept {
    if (residual)
        norm_rows<V, Reduction::Residual>(x, residual, weight, y, rows, n, eps);
    else
        norm_rows<V, Reduction::Plain>(x, residual, weight, y, rows, n, eps);
}

template<class V, Layout layout, bool fused, Element Src, Element T>
inline void rotate_block(const Src* x, const T* weight, T* y, typename V::Vec scale,
                         const float* cos, const float* sin, std::size_t pairs,
                         std::size_t i) noexcept {
    const auto left = layout == Layout::NeoX ? i : 2 * i;
    const auto right = layout == Layout::NeoX ? i + pairs : left + V::width;
    auto a = read<V, fused>(x, weight, scale, left);
    auto b = read<V, fused>(x, weight, scale, right);
    V::template rotate<layout>(a, b, cos + i, sin + i);
    V::store(y + left, a);
    V::store(y + right, b);
}

template<class V, Layout layout, bool fused, Element Src, Element T>
void rotate_head(const Src* x, const T* weight, T* y, float inv, std::size_t n,
                 const float* cos, const float* sin, std::size_t dim) noexcept {
    const auto pairs = dim / 2;
    const auto scale = V::splat(inv);
    std::size_t i = 0;
    for (; i + V::width <= pairs; i += V::width)
        rotate_block<V, layout, fused>(x, weight, y, scale, cos, sin, pairs, i);
    for (; i < pairs; ++i)
        rotate_block<Scalar, layout, fused>(x, weight, y, inv, cos, sin, pairs, i);

    if constexpr (fused) {
        normalize_range<V>(x, weight, y, inv, dim, n);
    } else if (x != y && dim < n) {
        std::memcpy(y + dim, x + dim, (n - dim) * sizeof(T));
    }
}

template<class V, Layout layout, bool fused, Element T>
void rope_rows(const T* x, const T* weight, T* y, Shape shape, const std::int32_t* positions,
               RopeTables tables, float eps) noexcept {
    // One scratch buffer per fused call. Each head overwrites [0, n) in
    // the reduction before the rotation reads it, including scalar tails.
    constexpr std::size_t capacity = 256;
    alignas(32) float cache[fused ? capacity : 1]{};
    const auto n = shape.head_dim;
    const auto dim = tables.rotary_dim;
    for (std::size_t t = 0; t < shape.n_tokens; ++t) {
        const auto offset = static_cast<std::size_t>(positions[t]) * (dim / 2);
        const auto* cos = tables.cos + offset;
        const auto* sin = tables.sin + offset;
        for (std::size_t h = 0; h < shape.n_heads; ++h) {
            if constexpr (!fused) {
                rotate_head<V, layout, false>(x, weight, y, 1.0f, n, cos, sin, dim);
            } else {
                // Read the input once for common head sizes. Stage only the
                // unscaled FP32 values, never a normalized tensor.
                if (n <= capacity) {
                    const auto inv = inverse_rms<V, Reduction::Cache, T>(x, nullptr, cache, n, eps);
                    rotate_head<V, layout, true>(cache, weight, y, inv, n, cos, sin, dim);
                } else {
                    const auto inv = inverse_rms<V, Reduction::Plain, T>(x, nullptr, nullptr, n, eps);
                    rotate_head<V, layout, true>(x, weight, y, inv, n, cos, sin, dim);
                }
            }
            x += n;
            y += n;
        }
    }
}

template<class V, Element T>
void rope_kernel(const T* x, const T* weight, T* y, Shape shape, const std::int32_t* positions,
                 RopeTables tables, Layout layout, float eps) noexcept {
    if (layout == Layout::NeoX) {
        if (weight) rope_rows<V, Layout::NeoX, true>(x, weight, y, shape, positions, tables, eps);
        else rope_rows<V, Layout::NeoX, false>(x, weight, y, shape, positions, tables, eps);
    } else {
        if (weight) rope_rows<V, Layout::GPTJ, true>(x, weight, y, shape, positions, tables, eps);
        else rope_rows<V, Layout::GPTJ, false>(x, weight, y, shape, positions, tables, eps);
    }
}

} // namespace
} // namespace simd_rmsnorm_rope::detail
