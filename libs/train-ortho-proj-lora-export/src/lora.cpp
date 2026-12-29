#include "detail.hpp"

#include <array>
#include <cstring>
#include <functional>
#include <utility>

namespace ortho_lora {
namespace {
using detail::multiply;
using detail::narrow;
using detail::require;
using Input = std::span<const float>;

void disjoint(Input a, Input b) {
    const std::less<const float*> before;
    require(!before(a.data(), b.data() + b.size()) ||
            !before(b.data(), a.data() + a.size()), "overlapping buffers");
}

void check_inputs(Shape s, Input w, Input u, float scale) {
    detail::check_shape(s);
    require(s.rank <= s.in, "projection rank exceeds input dimension");
    require(w.size() == multiply(s.out, s.in) && u.size() == multiply(s.in, s.rank),
            "invalid W or U length");
    require(std::isfinite(scale), "scale must be finite");
}

void compute(Shape s, Input w, Input u, float scale, std::span<float> a, std::span<float> b) {
    for (std::size_t j = 0; j < s.in; ++j)
        for (std::size_t r = 0; r < s.rank; ++r)
            a[r * s.in + j] = u[j * s.rank + r];

    // Accumulate consecutive U columns together. Each dot product visits W
    // in the same order, including in the scalar remainder.
    constexpr std::size_t width = 8;
    for (std::size_t i = 0; i < s.out; ++i) {
        const float* row = w.data() + i * s.in;
        std::size_t r = 0;
        for (; s.rank - r >= width; r += width) {
            std::array<double, width> sums{};
            for (std::size_t j = 0; j < s.in; ++j) {
                const double v = row[j];
                const float* cols = u.data() + j * s.rank + r;
                for (std::size_t c = 0; c < width; ++c)
                    sums[c] += v * cols[c];
            }
            for (std::size_t c = 0; c < width; ++c)
                b[i * s.rank + r + c] = narrow(-scale * sums[c]);
        }
        for (; r < s.rank; ++r) {
            double sum = 0;
            for (std::size_t j = 0; j < s.in; ++j)
                sum += static_cast<double>(row[j]) * a[r * s.in + j];
            b[i * s.rank + r] = narrow(-scale * sum);
        }
    }
}

void check_weights(const Layer& layer, Input w) {
    detail::check_layer(layer);
    require(w.size() == multiply(layer.shape.in, layer.shape.out), "invalid weight length");
}
} // namespace

void factorize_into(Shape s, Input w, Input u, float scale,
                    std::span<float> a, std::span<float> b) {
    check_inputs(s, w, u, scale);
    require(a.size() == u.size() && b.size() == multiply(s.out, s.rank), "invalid output lengths");
    disjoint(a, w);
    disjoint(a, u);
    disjoint(b, w);
    disjoint(b, u);
    disjoint(a, b);
    compute(s, w, u, scale, a, b);
}

Layer factorize(std::string name, Shape s, Input w, Input u, float scale) {
    check_inputs(s, w, u, scale);
    Layer layer{std::move(name), s, std::vector<float>(u.size()),
                std::vector<float>(multiply(s.out, s.rank))};
    compute(s, w, u, scale, layer.a, layer.b);
    return layer;
}

void matvec(const Layer& layer, float alpha, Input w, Input x,
            std::span<float> y, std::span<double> work) {
    check_weights(layer, w);
    const auto s = layer.shape;
    require(std::isfinite(alpha), "alpha must be finite");
    require(x.size() == s.in && y.size() == s.out && work.size() == s.rank,
            "invalid vector or workspace length");
    disjoint(y, w);
    disjoint(y, layer.a);
    disjoint(y, layer.b);
    disjoint(y, x);
    for (std::size_t r = 0; r < s.rank; ++r) {
        double dot = 0;
        for (std::size_t j = 0; j < s.in; ++j)
            dot += static_cast<double>(layer.a[r * s.in + j]) * x[j];
        work[r] = dot;
    }
    const double multiplier = alpha / static_cast<double>(s.rank);
    for (std::size_t i = 0; i < s.out; ++i) {
        double base = 0;
        for (std::size_t j = 0; j < s.in; ++j)
            base += static_cast<double>(w[i * s.in + j]) * x[j];
        double correction = 0;
        for (std::size_t r = 0; r < s.rank; ++r)
            correction += layer.b[i * s.rank + r] * work[r];
        y[i] = narrow(base + multiplier * correction);
    }
}

WeightEdit::WeightEdit(const Layer& layer, std::span<float> weights, std::span<float> backup)
    : layer_(layer), weights_(weights), backup_(backup) {
    check_weights(layer, weights);
    require(backup.size() == weights.size(), "backup must match weights");
    disjoint(weights, backup);
    for (auto buffer : {weights, backup}) {
        disjoint(buffer, layer.a);
        disjoint(buffer, layer.b);
    }
    std::memcpy(backup.data(), weights.data(), weights.size_bytes());
}

void WeightEdit::render(double alpha) {
    if (alpha == 0) {
        std::memcpy(weights_.data(), backup_.data(), backup_.size_bytes());
        return;
    }
    const auto s = layer_.shape;
    const double multiplier = alpha / static_cast<double>(s.rank);
    for (std::size_t i = 0; i < s.out; ++i) {
        for (std::size_t j = 0; j < s.in; ++j) {
            double dot = 0;
            for (std::size_t r = 0; r < s.rank; ++r)
                dot += static_cast<double>(layer_.b[i * s.rank + r]) * layer_.a[r * s.in + j];
            const std::size_t p = i * s.in + j;
            weights_[p] = narrow(backup_[p] + multiplier * dot);
        }
    }
}

void WeightEdit::apply(float signed_alpha) {
    require(std::isfinite(signed_alpha), "alpha must be finite");
    const double next = alpha_ + signed_alpha;
    try {
        render(next);
    } catch (const std::overflow_error&) {
        render(alpha_);
        throw;
    }
    alpha_ = next;
}

} // namespace ortho_lora
