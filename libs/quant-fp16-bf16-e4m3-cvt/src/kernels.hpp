#pragma once

#include "fp_cvt/convert.hpp"

#include <array>

namespace fp_cvt::detail {

using kernel = void (*)(const void*, void*, std::size_t) noexcept;
using row = std::array<kernel, 5>;
using table = std::array<row, 5>;

// Index the table by source, then destination. Identity copies are handled
// once in the dispatcher, outside both sets of conversion loops.
template<class Implementation, format From, format To>
constexpr kernel entry() noexcept {
    if constexpr (From == To) return nullptr;
    else return &Implementation::template run<From, To>;
}

template<class Implementation, format From>
constexpr row make_row() noexcept {
    return {entry<Implementation, From, format::fp32>(),
            entry<Implementation, From, format::fp16>(),
            entry<Implementation, From, format::bf16>(),
            entry<Implementation, From, format::e4m3>(),
            entry<Implementation, From, format::e5m2>()};
}

template<class Implementation>
constexpr table make_table() noexcept {
    return {make_row<Implementation, format::fp32>(),
            make_row<Implementation, format::fp16>(),
            make_row<Implementation, format::bf16>(),
            make_row<Implementation, format::e4m3>(),
            make_row<Implementation, format::e5m2>()};
}

extern const table scalar_kernels;
extern const table avx2_kernels;

} // namespace fp_cvt::detail
