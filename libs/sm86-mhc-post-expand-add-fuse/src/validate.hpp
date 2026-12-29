#pragma once

#include <mhc/post_expand.hpp>

namespace mhc::detail {

// Compare byte distances without dereferencing addresses (including GPU pointers).
template<class A, class B>
bool overlaps(std::span<A> a, std::span<B> b) noexcept {
    if (a.empty() || b.empty()) {
        return false;
    }
    const auto x = reinterpret_cast<std::uintptr_t>(a.data());
    const auto y = reinterpret_cast<std::uintptr_t>(b.data());
    return x <= y ? y - x < a.size_bytes() : x - y < b.size_bytes();
}

inline bool valid(const Operation& op, const Scratch* scratch = nullptr) noexcept {
    if (op.m < 1 || op.m > max_tokens) {
        return false;
    }
    const auto n = static_cast<std::size_t>(op.m) * hidden;
    const auto weights = static_cast<std::size_t>(op.m) * streams;
    if (op.residual.size() < n * streams || op.routed.size() < n ||
        op.shared.size() < n || op.post.size() < weights || op.output.size() < n * streams ||
        (!op.mix.empty() && op.mix.size() < weights * streams)) {
        return false;
    }

    const auto out = op.output.first(n * streams);
    const auto residual = op.residual.first(n * streams);
    const auto touches_inputs = [&](std::span<bf16> dst) {
        return overlaps(dst, op.routed.first(n)) || overlaps(dst, op.shared.first(n)) ||
               overlaps(dst, op.post.first(weights)) ||
               (!op.mix.empty() && overlaps(dst, op.mix.first(weights * streams)));
    };
    if (touches_inputs(out) || (out.data() != residual.data() && overlaps(out, residual))) {
        return false;
    }
    if (!scratch) {
        return true;
    }
    if (scratch->sum.size() < n || scratch->expanded.size() < n * streams) {
        return false;
    }
    const auto sum = scratch->sum.first(n);
    const auto expanded = scratch->expanded.first(n * streams);
    const auto isolated = [&](std::span<bf16> dst) {
        return !touches_inputs(dst) && !overlaps(dst, residual) && !overlaps(dst, out);
    };
    return isolated(sum) && isolated(expanded) && !overlaps(sum, expanded);
}

} // namespace mhc::detail
