#pragma once

#include "mxfp8/swiglu.hpp"
#include <initializer_list>

namespace mxfp8::detail {

template<class T>
bool overlaps(std::span<float> dst, std::span<T> src) noexcept {
    const auto a = reinterpret_cast<std::uintptr_t>(dst.data());
    const auto b = reinterpret_cast<std::uintptr_t>(src.data());
    return a <= b ? b - a < dst.size_bytes() : a - b < src.size_bytes();
}

inline bool valid(const Problem& p, std::span<float> scratch, bool two_pass,
                  bool device = false) noexcept {
    if (p.tokens < 1 || p.tokens > max_tokens) return false;
    const auto count = std::size_t(p.tokens) * hidden;
    if (p.input.size() != count || p.output.size() != count ||
        overlaps(p.output, p.input)) return false;
    if (two_pass && (scratch.size() != workspace_floats(p.tokens) ||
                     overlaps(scratch, p.input) || overlaps(scratch, p.output))) return false;
    for (const auto& w : {p.weights.gate, p.weights.up, p.weights.down}) {
        if (w.values.size() != elements || w.exponents.size() != scales ||
            (device && reinterpret_cast<std::uintptr_t>(w.values.data()) % tile != 0) ||
            overlaps(p.output, w.values) || overlaps(p.output, w.exponents) ||
            (two_pass && (overlaps(scratch, w.values) || overlaps(scratch, w.exponents))))
            return false;
    }
    return true;
}

} // namespace mxfp8::detail
