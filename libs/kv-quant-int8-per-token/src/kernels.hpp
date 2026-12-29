// SPDX-License-Identifier: MIT
#pragma once

#include "kv_int8.hpp"
#include "online.hpp"

#include <limits>
#include <tuple>
#include <type_traits>

namespace kv_int8::detail {

template<class Row>
constexpr bool asymmetric = std::is_same_v<Row, Asym<Row::dim>>;

template<class Row>
float offset(const Row& row) noexcept {
    if constexpr (asymmetric<Row>) return row.zero_point;
    return 0.0f;
}

// Return the multiplier for the normal vector loop. A zero return means
// that a constant or extreme range was completely packed here.
template<class Row>
static float prepare(float lo, float hi, const float* x, Row& row) noexcept {
    using Limits = std::numeric_limits<float>;
    constexpr int top = asymmetric<Row> ? 255 : 127;
    if constexpr (asymmetric<Row>) row.zero_point = lo;
    const double range = asymmetric<Row> ? static_cast<double>(hi) - lo
                                         : std::max(std::abs(lo), std::abs(hi));
    if (range == 0) {
        row.scale = 1.0f;
        std::fill_n(row.data, Row::dim, 0);
        return 0.0f;
    }
    row.scale = std::max(static_cast<float>(range / top), Limits::denorm_min());
    const float base = offset(row);
    // Rounding the scale upward must not make a finite endpoint overflow.
    if (range > Limits::max() * 0.5 && static_cast<double>(row.scale) * top + base > Limits::max())
        row.scale = std::nextafter(row.scale, 0.0f);
    if (row.scale >= Limits::min() && range <= Limits::max()) return 1.0f / row.scale;

    using Code = std::remove_extent_t<decltype(row.data)>;
    // A float reciprocal or the subtraction x - min could overflow.
    for (std::size_t i = 0; i < Row::dim; ++i) {
        const double q = std::nearbyint((static_cast<double>(x[i]) - base) / row.scale);
        row.data[i] = static_cast<Code>(
            std::clamp(q, asymmetric<Row> ? 0.0 : -127.0, static_cast<double>(top)));
    }
    return 0.0f;
}

template<class... Rows>
using KernelTables = std::tuple<Kernels<Rows>...>;
using Tables = KernelTables<Sym<64>, Sym<128>, Sym<192>, Sym<256>,
                            Asym<64>, Asym<128>, Asym<192>, Asym<256>>;

template<class Ops, class Row>
constexpr Kernels<Row> make_kernels() {
    return {Ops::pack, Ops::unpack, Ops::dot, Ops::accum, online<Ops, Row>};
}

template<template<class> class Ops, class... Rows>
constexpr Tables make_tables(std::type_identity<KernelTables<Rows...>>) {
    return {make_kernels<Ops<Rows>, Rows>()...};
}

extern const Tables scalar_tables;
extern const Tables avx2_tables;
int scalar_dot(const std::int8_t*, const std::int8_t*, std::size_t) noexcept;
int avx2_dot(const std::int8_t*, const std::int8_t*, std::size_t) noexcept;
int vnni_dot(const std::int8_t*, const std::int8_t*, std::size_t) noexcept;

} // namespace kv_int8::detail
