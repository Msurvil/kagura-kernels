// SPDX-License-Identifier: MIT
#include "validation.hpp"

#include <limits>

namespace mxfp8 {

std::size_t workspace_floats(Shape s) noexcept {
    if (s.m < 1 || s.m > 8 || s.n < 1 || s.k_a < 1 || s.k_b < 1 ||
        s.k_a % block_size != 0 || s.k_b % block_size != 0) {
        return 0;
    }
    constexpr auto limit = (std::numeric_limits<std::size_t>::max)();
    const auto n = static_cast<std::size_t>(s.n);
    const auto k = static_cast<std::size_t>(s.k_a > s.k_b ? s.k_a : s.k_b);
    if (n > limit / k || k > limit / sizeof(float) / s.m ||
        n > limit / (2 * sizeof(float)) / s.m) {
        return 0;
    }
    return 2 * n * s.m;
}

namespace detail {
namespace {

bool aligned(const void* ptr, std::size_t alignment) noexcept {
    return ptr && reinterpret_cast<std::uintptr_t>(ptr) % alignment == 0;
}

bool overlaps(const void* a, std::size_t bytes_a, const void* b, std::size_t bytes_b) noexcept {
    const auto x = reinterpret_cast<std::uintptr_t>(a);
    const auto y = reinterpret_cast<std::uintptr_t>(b);
    return x <= y ? y - x < bytes_a : x - y < bytes_b;
}

bool overlaps_inputs(const Problem& p, const void* out, std::size_t bytes) noexcept {
    const auto hits = [&](Group g, std::size_t k) {
        const auto weights = p.shape.n * k;
        return overlaps(out, bytes, g.weights, weights) ||
               overlaps(out, bytes, g.scales, weights / block_size) ||
               overlaps(out, bytes, g.x, p.shape.m * k * sizeof(float));
    };
    return hits(p.wo_a, p.shape.k_a) || hits(p.wo_b, p.shape.k_b);
}

} // namespace

bool valid(const Problem& p, bool vectorized) noexcept {
    const auto group_ok = [vectorized](Group g) {
        return aligned(g.weights, vectorized ? 16 : 1) && g.scales &&
               aligned(g.x, vectorized ? 16 : alignof(float));
    };
    const auto bytes = workspace_floats(p.shape) / 2 * sizeof(float);
    return bytes && group_ok(p.wo_a) && group_ok(p.wo_b) &&
           aligned(p.y, alignof(float)) && aligned(p.residual, alignof(float)) &&
           (p.y == p.residual || !overlaps(p.y, bytes, p.residual, bytes)) &&
           !overlaps_inputs(p, p.y, bytes);
}

bool valid_workspace(const Problem& p, float* workspace, std::size_t count) noexcept {
    const auto needed = workspace_floats(p.shape);
    const auto bytes = needed * sizeof(float);
    return count >= needed && aligned(workspace, alignof(float)) &&
           !overlaps(workspace, bytes, p.y, bytes / 2) &&
           !overlaps(workspace, bytes, p.residual, bytes / 2) &&
           !overlaps_inputs(p, workspace, bytes);
}

} // namespace detail
} // namespace mxfp8
