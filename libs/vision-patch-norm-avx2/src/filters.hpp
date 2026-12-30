#pragma once

#include "kernel.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace vision_patch_norm::detail {

// Coordinates are in units of 1 / (2 * output). Keeping support endpoints
// integral prevents spurious taps at exact pixel centers and filter zeros.
class Axis {
public:
    Axis(int input, int output, Filter filter) noexcept
        : input_(input), output_(output), step_(2 * output_),
          scale_(2 * std::max(input_, output_)),
          radius_(scale_ * (filter == Filter::bilinear ? 1 : 2)),
          filter_(filter) {}

    std::size_t capacity() const noexcept {
        const auto taps = (2 * radius_ + step_ - 1) / step_;
        return static_cast<std::size_t>(std::min(input_, taps));
    }

    Window make(std::int64_t index, double* weights) const noexcept {
        if (input_ == 1 || input_ == output_) {
            weights[0] = 1.0;
            return {input_ == 1 ? 0 : static_cast<std::size_t>(index), 1, weights};
        }
        const auto center = (2 * index + 1) * input_ - output_;
        const auto lower = center - radius_;
        const auto begin = lower < 0 ? (lower + 1) / step_ : lower / step_ + 1;
        const auto end = (center + radius_ - 1) / step_;
        const auto first = clamp(begin);
        const auto count = static_cast<std::size_t>(clamp(end) - first + 1);
        std::fill_n(weights, count, 0.0);
        double total = 0.0;
        for (auto i = begin; i <= end; ++i) {
            const double distance = static_cast<double>(std::abs(i * step_ - center));
            const double w = evaluate(distance / static_cast<double>(scale_));
            weights[clamp(i) - first] += w;
            total += w;
        }
        for (std::size_t i = 0; i < count; ++i) {
            weights[i] /= total;
        }
        return {static_cast<std::size_t>(first), count, weights};
    }

private:
    std::int64_t clamp(std::int64_t i) const noexcept {
        return std::clamp<std::int64_t>(i, 0, input_ - 1);
    }

    double evaluate(double x) const noexcept {
        if (filter_ == Filter::bilinear) {
            return 1.0 - x;
        }
        if (x < 1.0) {
            return 1.0 + (1.5 * x - 2.5) * x * x;
        }
        const double d = 2.0 - x;
        return 0.5 * (1.0 - x) * d * d;
    }

    std::int64_t input_, output_, step_, scale_, radius_;
    Filter filter_;
};

} // namespace vision_patch_norm::detail
