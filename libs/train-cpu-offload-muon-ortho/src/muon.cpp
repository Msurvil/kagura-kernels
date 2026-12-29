#include <muon/muon.hpp>

#include "kernels.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <stdexcept>
#include <utility>

namespace muon {
namespace {

using std::size_t;

Backend resolve(Backend backend) {
    switch (backend) {
    case Backend::automatic:
        return avx2_available() ? Backend::avx2 : Backend::scalar;
    case Backend::scalar:
        return backend;
    case Backend::avx2:
        if (!avx2_available()) {
            throw std::invalid_argument("AVX2 and FMA are unavailable");
        }
        return backend;
    }
    throw std::invalid_argument("unknown backend");
}

size_t elements(size_t rows, size_t cols) {
    if (rows == 0 || cols == 0) {
        throw std::invalid_argument("matrix dimensions must be positive");
    }
    if (rows > std::numeric_limits<size_t>::max() / sizeof(float) / cols) {
        throw std::length_error("matrix size overflow");
    }
    return rows * cols;
}

void check_size(std::span<const float> buffer, size_t expected) {
    if (buffer.size() != expected) {
        throw std::invalid_argument("incorrect matrix extent");
    }
}

void require_disjoint(std::span<const float> a, std::span<const float> b) {
    const std::less<const float*> before;
    if (before(a.data(), b.data() + b.size()) && before(b.data(), a.data() + a.size())) {
        throw std::invalid_argument("overlapping matrix buffers");
    }
}

void check_epsilon(float epsilon) {
    if (!(epsilon > 0.0f && std::isfinite(epsilon))) {
        throw std::invalid_argument("epsilon must be finite and positive");
    }
}

float checked_float(double value) {
    constexpr double limit = std::numeric_limits<float>::max();
    if (!(value >= -limit && value <= limit)) {
        throw std::domain_error("nonfinite or out-of-range optimizer value");
    }
    return static_cast<float>(value);
}

void transpose(const float* src, float* dst, size_t rows, size_t cols) noexcept {
    constexpr size_t block = 32;
    for (size_t i = 0; i < rows; i += block) {
        for (size_t j = 0; j < cols; j += block) {
            for (size_t r = i; r < std::min(rows, i + block); ++r) {
                for (size_t c = j; c < std::min(cols, j + block); ++c) {
                    dst[c * rows + r] = src[r * cols + c];
                }
            }
        }
    }
}

// x and y exchange roles between iterations. The velocity staging area lets
// the caller keep the old state until the entire proposed step is valid.
struct Scratch {
    size_t count, side, width;
    float *x, *y, *next_velocity, *gram, *polynomial, *panel;

    Scratch(float* base, size_t rows, size_t cols) noexcept
        : count(rows * cols), side(std::min(rows, cols)), width(std::max(rows, cols)),
          x(base), y(x + count), next_velocity(y + count), gram(next_velocity + count),
          polynomial(gram + side * side), panel(polynomial + side * side) {}
};

void gram_product(Backend backend, const Scratch& s, const float* src,
                  float* out, size_t inner) noexcept {
    detail::multiply(backend, s.panel, {s.side, s.side, inner, src, src, out, true});
}

// Input and result are both in s.x, in the original orientation.
void project(Backend backend, Scratch& s, bool tall, float epsilon) {
    double sum = 0.0;
    for (size_t i = 0; i < s.count; ++i) {
        const double value = s.x[i];
        sum += value * value;
    }
    if (!std::isfinite(sum)) {
        throw std::domain_error("nonfinite orthogonalization input");
    }
    if (sum == 0.0) {
        return;
    }
    const double scale = 1.0 / (std::sqrt(sum) + epsilon);
    for (size_t i = 0; i < s.count; ++i) {
        s.x[i] = static_cast<float>(s.x[i] * scale);
    }
    if (tall) {
        transpose(s.x, s.y, s.width, s.side);
        std::swap(s.x, s.y);
    }

    constexpr float a = 3.4445f, b = -4.7750f, c = 2.0315f;
    for (int iteration = 0; iteration < 5; ++iteration) {
        gram_product(backend, s, s.x, s.gram, s.width);
        // G is symmetric, so GG^T is G^2. Form bG + cG^2 before multiplying X.
        gram_product(backend, s, s.gram, s.polynomial, s.side);
        for (size_t i = 0; i < s.side * s.side; ++i) {
            s.polynomial[i] = b * s.gram[i] + c * s.polynomial[i];
        }
        detail::multiply(backend, s.panel, {s.side, s.width, s.side, s.polynomial,
                                             s.x, s.y, false});
        for (size_t i = 0; i < s.count; ++i) {
            s.y[i] += a * s.x[i];
        }
        std::swap(s.x, s.y);
    }
    if (tall) {
        transpose(s.x, s.y, s.side, s.width);
        std::swap(s.x, s.y);
    }
}

} // namespace

Workspace::Workspace(size_t rows, size_t cols, Backend backend)
    : rows_(rows), cols_(cols), backend_(resolve(backend)) {
    const auto count = elements(rows, cols);
    const auto side = std::min(rows, cols);
    const auto square = side * side;
    const auto packed = backend_ == Backend::avx2 ? detail::panel_size : 0;
    const auto limit = arena_.max_size() - packed;
    if (count > limit / 3 || square > (limit - 3 * count) / 2) {
        throw std::length_error("scratch size overflow");
    }
    arena_.resize(3 * count + 2 * square + packed);
}

void Workspace::gemm(std::span<const float> left, std::span<const float> right,
                     std::span<float> output, size_t inner) {
    check_size(left, elements(rows_, inner));
    check_size(right, elements(inner, cols_));
    check_size(output, rows_ * cols_);
    require_disjoint(left, output);
    require_disjoint(right, output);
    const Scratch s(arena_.data(), rows_, cols_);
    detail::multiply(backend_, s.panel,
                     {rows_, cols_, inner, left.data(), right.data(), output.data(), false});
}

void Workspace::gram(std::span<const float> input, std::span<float> output) {
    const Scratch s(arena_.data(), rows_, cols_);
    check_size(input, s.count);
    check_size(output, s.side * s.side);
    require_disjoint(input, output);
    const float* src = input.data();
    if (rows_ > cols_) {
        transpose(src, s.x, rows_, cols_);
        src = s.x;
    }
    gram_product(backend_, s, src, output.data(), s.width);
}

void Workspace::orthogonalize(std::span<const float> input, std::span<float> output,
                              float epsilon) {
    Scratch s(arena_.data(), rows_, cols_);
    check_size(input, s.count);
    check_size(output, s.count);
    check_epsilon(epsilon);
    std::copy(input.begin(), input.end(), s.x);
    project(backend_, s, rows_ > cols_, epsilon);
    std::copy_n(s.x, s.count, output.data());
}

void Workspace::step(std::span<float> weights, std::span<const float> gradient,
                     std::span<float> velocity, const Options& options) {
    Scratch s(arena_.data(), rows_, cols_);
    check_size(weights, s.count);
    check_size(gradient, s.count);
    check_size(velocity, s.count);
    require_disjoint(weights, gradient);
    require_disjoint(weights, velocity);
    require_disjoint(gradient, velocity);
    check_epsilon(options.epsilon);
    const double lr = options.learning_rate;
    const double beta = options.momentum;
    const double decay = options.weight_decay;
    if (!(lr >= 0 && std::isfinite(lr) && beta >= 0 && beta < 1 &&
          decay >= 0 && std::isfinite(decay))) {
        throw std::invalid_argument("invalid learning rate, momentum or weight decay");
    }

    for (size_t i = 0; i < s.count; ++i) {
        s.next_velocity[i] = checked_float(beta * velocity[i] + gradient[i]);
        s.x[i] = checked_float(gradient[i] + beta * s.next_velocity[i]);
    }
    project(backend_, s, rows_ > cols_, options.epsilon);

    const double retention = 1.0 - lr * decay;
    const double update = lr * std::sqrt(static_cast<double>(s.width));
    for (size_t i = 0; i < s.count; ++i) {
        s.y[i] = checked_float(retention * weights[i] - update * s.x[i]);
    }
    std::copy_n(s.y, s.count, weights.data());
    std::copy_n(s.next_velocity, s.count, velocity.data());
}

} // namespace muon
