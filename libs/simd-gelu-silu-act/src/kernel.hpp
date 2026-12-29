#pragma once
#include "simd_act.hpp"

namespace simd_act::detail {

template<Element T>
void scalar(Op, Layout, const T*, const T*, T*, std::size_t) noexcept;
template<Element T>
void avx2(Op, Layout, const T*, const T*, T*, std::size_t) noexcept;

// Specialize each inner loop at compile time. Only the first three operations
// have gated layouts.
template<Op op, class F>
void select_layout(Layout layout, F f) {
    if (layout == Layout::Split) f.template operator()<op, Layout::Split>();
    else if (layout == Layout::Pairs) f.template operator()<op, Layout::Pairs>();
    else f.template operator()<op, Layout::Unary>();
}

template<class F>
void select(Op op, Layout layout, F f) {
    switch (op) {
    case Op::Silu:  return select_layout<Op::Silu>(layout, f);
    case Op::Erf:   return select_layout<Op::Erf>(layout, f);
    case Op::Tanh:  return select_layout<Op::Tanh>(layout, f);
    case Op::Quick: return f.template operator()<Op::Quick, Layout::Unary>();
    case Op::Relu2: return f.template operator()<Op::Relu2, Layout::Unary>();
    }
}

} // namespace simd_act::detail
