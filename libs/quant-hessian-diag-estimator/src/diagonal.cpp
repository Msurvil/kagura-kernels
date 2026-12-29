#include "qhess/diagonal.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace qhess {

InputDiagonal::InputDiagonal(std::size_t width) : mean_(width), sample_(width) {
    if (width == 0) {
        throw std::invalid_argument("input width must be positive");
    }
}

void InputDiagonal::observe(std::span<const double> input, double curvature) {
    if (input.size() != mean_.size() || input.empty()) {
        throw std::invalid_argument("input width mismatch");
    }
    if (!std::isfinite(curvature) || curvature < 0) {
        throw std::invalid_argument("curvature must be finite and nonnegative");
    }
    if (samples_ == std::numeric_limits<std::uint64_t>::max()) {
        throw std::overflow_error("sample count overflow");
    }

    // Validate the entire observation before changing any running means.
    for (std::size_t i = 0; i < input.size(); ++i) {
        const double x = input[i];
        if (!std::isfinite(x)) {
            throw std::invalid_argument("nonfinite input");
        }
        sample_[i] = curvature * x * x * 2.0;
        if (!std::isfinite(sample_[i])) {
            throw std::overflow_error("weighted square overflow");
        }
    }
    const double fraction = 1.0 / static_cast<double>(++samples_);
    for (std::size_t i = 0; i < mean_.size(); ++i) {
        mean_[i] += (sample_[i] - mean_[i]) * fraction;
    }
}

void InputDiagonal::reset() noexcept {
    samples_ = 0;
    std::fill(mean_.begin(), mean_.end(), 0.0);
}

std::span<const double> InputDiagonal::diagonal() const {
    if (samples_ == 0) {
        throw std::logic_error("no input samples");
    }
    return mean_;
}

void InputDiagonal::expand(std::span<const double> downstream, std::span<double> out) const {
    const auto inputs = diagonal();
    if (downstream.empty() || inputs.empty() || out.size() % inputs.size() != 0 ||
        out.size() / inputs.size() != downstream.size()) {
        throw std::invalid_argument("expected rows times input width weights");
    }
    std::size_t offset = 0;
    for (const double scale : downstream) {
        if (!std::isfinite(scale)) {
            throw std::invalid_argument("nonfinite downstream curvature");
        }
        for (const double value : inputs) {
            const double entry = value * scale;
            if (!std::isfinite(entry)) {
                throw std::overflow_error("expanded diagonal overflow");
            }
            out[offset++] = entry;
        }
    }
}

Hutchinson::Hutchinson(std::size_t dimension)
    : signs_(dimension), product_(dimension), mean_(dimension) {
    if (dimension == 0) {
        throw std::invalid_argument("probe dimension must be positive");
    }
}

void Hutchinson::check_request(std::size_t dimension, std::size_t probes) const {
    if (dimension == 0 || dimension != signs_.size() || probes == 0) {
        throw std::invalid_argument("invalid probe dimension or count");
    }
}

void Hutchinson::draw(Generator& generator) {
    std::uint64_t bits = 0;
    for (std::size_t i = 0; i < signs_.size(); ++i) {
        if (i % 64 == 0) {
            bits = generator();
        }
        signs_[i] = (bits & 1U) ? 1.0 : -1.0;
        bits >>= 1;
    }
    // An incomplete product must not silently reuse values from an earlier probe.
    std::fill(product_.begin(), product_.end(), std::numeric_limits<double>::quiet_NaN());
}

void Hutchinson::accumulate(std::size_t count) {
    const double fraction = 1.0 / static_cast<double>(count);
    for (std::size_t i = 0; i < signs_.size(); ++i) {
        if (!std::isfinite(product_[i])) {
            throw std::invalid_argument("Hessian-vector product must fill every entry with a finite value");
        }
        const double value = signs_[i] * product_[i];
        mean_[i] = count == 1 ? value : std::lerp(mean_[i], value, fraction);
    }
}

double Hutchinson::finish(std::span<double> out) const {
    double trace = 0;
    double correction = 0;
    for (const double value : mean_) {
        const double sum = trace + value;
        correction += std::abs(trace) >= std::abs(value) ? (trace - sum) + value
                                                         : (value - sum) + trace;
        trace = sum;
    }
    trace += correction;
    if (!std::isfinite(trace)) {
        throw std::overflow_error("trace overflow");
    }
    std::copy(mean_.begin(), mean_.end(), out.begin());
    return trace;
}

void regularize(std::span<double> diagonal, double damp) {
    if (diagonal.empty() || !std::isfinite(damp) || damp < 0) {
        throw std::invalid_argument("expected a nonempty diagonal and finite nonnegative damping");
    }
    double mean = 0;
    double peak = 0;
    for (std::size_t i = 0; i < diagonal.size(); ++i) {
        if (!std::isfinite(diagonal[i])) {
            throw std::invalid_argument("nonfinite diagonal");
        }
        const double value = std::max(0.0, diagonal[i]);
        peak = std::max(peak, value);
        mean += (value - mean) / static_cast<double>(i + 1);
    }
    const double shift = damp * mean;
    if (!std::isfinite(peak + shift)) {
        throw std::overflow_error("regularization overflow");
    }
    for (double& value : diagonal) {
        const double adjusted = std::max(0.0, value) + shift;
        // A constant-zero diagonal cannot acquire a positive shift from its mean.
        value = adjusted > 0 ? adjusted : std::numeric_limits<double>::min();
    }
}

} // namespace qhess
