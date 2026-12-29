#include "moe/projections.hpp"

#include "dot.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#if defined(MOE_HAS_AVX2) && defined(_MSC_VER)
#include <intrin.h>
#endif

namespace moe {
namespace {

using Size = std::uint32_t;

float dot_scalar(const float* x, const float* y, Size n) noexcept {
    float sum = 0.0f;
    for (Size i = 0; i < n; ++i) {
        sum = std::fma(x[i], y[i], sum);
    }
    return sum;
}

#ifdef MOE_HAS_AVX2
bool supports_avx2_fma() noexcept {
#ifdef _MSC_VER
    int info[4]{};
    __cpuid(info, 0);
    if (info[0] < 7) {
        return false;
    }
    __cpuidex(info, 1, 0);
    constexpr int required = (1 << 12) | (1 << 27) | (1 << 28);
    if ((info[2] & required) != required || (_xgetbv(0) & 6) != 6) {
        return false;
    }
    __cpuidex(info, 7, 0);
    return (info[1] & (1 << 5)) != 0;
#else
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
}
#endif

Size tile_count(Size rows, Size per_tile) {
    if (!rows || !per_tile) {
        throw std::invalid_argument("row and tile dimensions must be positive");
    }
    return 1 + (rows - 1) / per_tile;
}

void check_matrix(std::size_t elements, Size rows, Size columns) {
    if (!columns || elements / columns < rows) {
        throw std::invalid_argument("matrix does not fit its storage");
    }
}

} // namespace

Projections::Projections(Shape shape, std::span<const ExpertView> views)
    : shape_(shape), dot_(dot_scalar) {
    if (views.size() > max_experts) {
        throw std::invalid_argument("too many experts");
    }
    batch_ = {static_cast<Size>(views.size()), shape.tokens,
              tile_count(shape.hidden, shape.p1_rows), tile_count(shape.output, shape.p2_rows)};
    batch_.validate();
    for (Size e = 0; e < batch_.experts; ++e) {
        const auto& v = views[e];
        check_matrix(v.input.size(), shape.tokens, v.input_width);
        check_matrix(v.gate.size(), shape.hidden, v.input_width);
        check_matrix(v.up.size(), shape.hidden, v.input_width);
        check_matrix(v.down.size(), shape.output, shape.hidden);
        check_matrix(v.hidden.size(), shape.tokens, shape.hidden);
        check_matrix(v.output.size(), shape.tokens, shape.output);
        views_[e] = v;
    }
#ifdef MOE_HAS_AVX2
    if (supports_avx2_fma()) {
        dot_ = detail::dot_avx2;
    }
#endif
}

Work Projections::work() & noexcept {
    return {batch_, this, gate_up, down};
}

bool Projections::uses_avx2() const noexcept { return dot_ != dot_scalar; }

void Projections::gate_up(void* context, Tile tile) noexcept {
    const auto& self = *static_cast<Projections*>(context);
    const auto& v = self.views_[tile.expert];
    const auto& s = self.shape_;
    const Size first = tile.index * s.p1_rows;
    const Size end = first + (std::min)(s.p1_rows, s.hidden - first);
    for (Size row = first; row < end; ++row) {
        const std::size_t base = std::size_t(row) * v.input_width;
        for (Size m = 0; m < tile.tokens; ++m) {
            const auto* x = v.input.data() + std::size_t(m) * v.input_width;
            const float g = self.dot_(x, v.gate.data() + base, v.input_width);
            const float u = self.dot_(x, v.up.data() + base, v.input_width);
            const float silu = g / (1.0f + std::exp(-g));
            v.hidden[std::size_t(m) * s.hidden + row] = silu * u;
        }
    }
}

void Projections::down(void* context, Tile tile) noexcept {
    const auto& self = *static_cast<Projections*>(context);
    const auto& v = self.views_[tile.expert];
    const auto& s = self.shape_;
    const Size first = tile.index * s.p2_rows;
    const Size end = first + (std::min)(s.p2_rows, s.output - first);
    for (Size row = first; row < end; ++row) {
        const auto* weights = v.down.data() + std::size_t(row) * s.hidden;
        for (Size m = 0; m < tile.tokens; ++m) {
            const auto* h = v.hidden.data() + std::size_t(m) * s.hidden;
            v.output[std::size_t(m) * s.output + row] = self.dot_(h, weights, s.hidden);
        }
    }
}

} // namespace moe
