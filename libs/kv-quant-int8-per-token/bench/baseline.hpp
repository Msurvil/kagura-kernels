// SPDX-License-Identifier: MIT
#pragma once

#include "online.hpp"

#include <cstdint>

namespace bench {
constexpr std::size_t D = 128;

template<class T>
struct FloatRow {
    static constexpr std::size_t dim = D;
    T data[D];
};
using F32 = FloatRow<float>;
using F16 = FloatRow<std::uint16_t>;

template<class Row>
struct Baseline {
    void (*pack)(const float*, Row&);
    float (*dot)(const float*, const Row&);
    void (*accum)(float*, float, const Row&);
    void (*decode)(const float*, const Row*, const Row*, std::size_t, float*, float);
};

template<class Row, class Ops>
constexpr Baseline<Row> baseline() {
    return {Ops::pack, Ops::dot, Ops::accum, kv_int8::detail::online<Ops, Row>};
}

#ifdef KV_HAVE_F16C
extern const Baseline<F32> avx_f32;
extern const Baseline<F16> avx_f16;
#endif
} // namespace bench
